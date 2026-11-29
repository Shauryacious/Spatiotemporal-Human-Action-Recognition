"""Render the pilot with Pillow and a self-contained print layout."""

import base64
import html
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#142531"
MUTED = "#526471"
GRID = "#d4dde0"
PAPER = "#ffffff"
TEAL = "#006e68"
BLUE = "#315c93"
RUST = "#9d441d"
COLORS = (TEAL, BLUE, "#735896", RUST, "#8495a0")
METHOD_HEADERS = [
    "Method",
    "Project training GPU cost",
    "Open vocabulary",
    "Schema validation",
    "Live streaming",
]
SCORE_HEADERS = [
    "Baseline",
    "Recognition F1",
    "mAP@.30",
    "mAP@.50",
    "mAP@.75",
    "Avg mAP",
    "Boundary MAE (s)",
    "Negative FP",
]
STAGES = {
    "recognize": "Recognition",
    "temporal": "Temporal",
    "refine": "Refinement",
    "spatial": "Spatial",
    "other": "Other pipeline work",
}
AP = [("map_03", "mAP@.30"), ("map_05", "mAP@.50"), ("map_075", "mAP@.75"), ("avg_map", "Avg mAP")]
FONT_PATHS = (
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


def num(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def fp(row):
    negative = row.get("negative_query") or {}
    value = negative.get("false_positive")
    return ("Yes" if value else "No") if value is not None else "Unknown"


def score_rows(summary):
    return [
        [
            row["baseline"],
            num(row["recognition_f1"]),
            *[num(row[key]) for key, _ in AP],
            num(row["boundary_mae_sec"]),
            fp(row),
        ]
        for row in summary["baselines"]
    ]


def system_rows(summary):
    return [
        [
            row["baseline"],
            num(row["systems"].get("avg_latency_sec")),
            num(row["systems"].get("calls_per_video_min"), 2),
            num(row["systems"].get("tokens_per_video_min"), 1),
            str(row["systems"].get("cache_hits", "—")),
        ]
        for row in summary["baselines"]
    ]


def timeline_rows(summary):
    demo = summary["demo"]
    rows = []
    for kind, items in (
        ("Ground truth", demo["ground_truth"]),
        ("B4 predicted", demo["predictions"]),
    ):
        for item in items:
            rows.append(
                [
                    kind,
                    item["label"],
                    num(item["start_sec"]),
                    num(item["end_sec"]),
                    num(item.get("best_tiou")),
                    num(item.get("confidence")),
                    str(item.get("observed_boxes", "—")),
                ]
            )
    return rows


def case_rows(summary):
    rows = []
    for row in summary["baselines"]:
        baseline = row["baseline"]
        negative = row.get("negative_query")
        if negative and negative["status"] != "failed":
            if negative["false_positive"]:
                rows.append(
                    [baseline, negative["video_id"], "Action emitted for the mismatched query"]
                )
            if negative["status"] == "partial":
                rows.append(
                    [baseline, negative["video_id"], "Partial coverage on the mismatched query"]
                )
        for failure in row["failures"]:
            suffix = " (negative query)" if failure["negative_query"] else ""
            rows.append(
                [
                    baseline,
                    failure["video_id"] + suffix,
                    f"{failure['code']} · {failure['model_calls']} submitted calls",
                ]
            )
        for video in row["videos"]:
            details = []
            if video["status"] == "partial":
                details.append("Partial result")
            if video["warnings"]:
                details.append(", ".join(video["warnings"]))
            failed = (video["coverage"] or {}).get("failed_intervals", [])
            if failed:
                details.append("Failed windows " + ", ".join(f"{a:g}–{b:g}s" for a, b in failed))
            if misses := video["missed_temporal"]:
                details.append(f"{len(misses)} unmatched intervals at tIoU ≥ 0.50")
            if baseline == "B1" and video["recognition_missed_labels"]:
                details.append(f"{len(video['recognition_missed_labels'])} missed labels")
            if extra := video["recognition_extra_labels"]:
                details.append(f"{len(extra)} extra labels")
            if baseline in {"B3", "B4"}:
                unlocalized = sum(not p["observed_boxes"] for p in video["predictions"])
                if unlocalized:
                    details.append(f"{unlocalized} predictions without observed boxes")
            if details:
                rows.append([baseline, video["video_id"], " · ".join(details)])
    return rows


class Canvas:
    def __init__(self, size):
        self.image = Image.new("RGB", size, PAPER)
        self.draw = ImageDraw.Draw(self.image)
        self.fonts = {}

    def text(self, x, y, value, size=25, fill=INK, anchor="lt"):
        if size not in self.fonts:
            path = next((path for path in FONT_PATHS if path.exists()), None)
            self.fonts[size] = (
                ImageFont.truetype(str(path), size) if path else ImageFont.load_default(size)
            )
        self.draw.text((x, y), str(value), font=self.fonts[size], fill=fill, anchor=anchor)

    def paragraph(self, x, y, value, width, size=25, fill=INK):
        for line in textwrap.wrap(value, width) or [""]:
            self.text(x, y, line, size, fill)
            y += int(size * 1.34)
        return y

    def table(self, x, y, headers, rows, widths, char_limits, size=24):
        for index, row in enumerate([headers, *rows]):
            lines = self.cell_lines(row, char_limits)
            height = max(map(len, lines)) * int(size * 1.34) + 26
            if index % 2 == 0:
                self.draw.rectangle((x, y, x + sum(widths), y + height), fill="#edf3f3")
            cell_x = x
            for items, width in zip(lines, widths):
                for line_index, line in enumerate(items):
                    self.text(
                        cell_x + 12,
                        y + 12 + int(size * 1.34) * line_index,
                        line,
                        size,
                        TEAL if index == 0 else INK,
                    )
                cell_x += width
            y += height
            self.draw.line((x, y, x + sum(widths), y), fill=GRID, width=1)
        return y

    @staticmethod
    def cell_lines(row, char_limits):
        return [textwrap.wrap(str(value), count) or [""] for value, count in zip(row, char_limits)]


def chart(summary, title, subtitle, height=700):
    canvas = Canvas((1560, height))
    canvas.text(50, 30, summary["status_label"], 21, RUST if summary["is_mock"] else TEAL)
    canvas.text(50, 73, title, 48)
    canvas.text(52, 137, subtitle, 25, MUTED)
    return canvas


def comparison(summary):
    canvas = chart(
        summary, "B1–B4 comparison", "Temporal average precision and matched boundary error"
    )
    rows = summary["baselines"]
    x, y, width, height = 100, 230, 990, 360
    for i in range(5):
        gy = y + height * i / 4
        canvas.draw.line((x, gy, x + width, gy), fill=GRID, width=2)
        canvas.text(x - 14, gy, f"{1 - i / 4:.2f}", 23, MUTED, "rm")
    for index, row in enumerate(rows):
        center = x + (index + 0.5) * width / len(rows)
        for series, (key, _) in enumerate(AP):
            value = row[key]
            if value is not None:
                left = center - 70 + 36 * series
                top = y + height * (1 - value)
                canvas.draw.rectangle(
                    (left, min(top, y + height - 4), left + 26, y + height), fill=COLORS[series]
                )
        canvas.text(center, y + height + 18, row["baseline"], 26, INK, "mt")
    for index, (_, name) in enumerate(AP):
        lx = 112 + 225 * index
        canvas.draw.rectangle((lx, 647, lx + 21, 668), fill=COLORS[index])
        canvas.text(lx + 32, 646, name, 23)
    canvas.table(
        1140,
        220,
        ["Run", "Boundary MAE"],
        [[row["baseline"], num(row["boundary_mae_sec"])] for row in rows],
        [92, 275],
        [6, 19],
    )
    canvas.paragraph(
        1152, 488, "Seconds, matched at tIoU ≥ 0.50. — indicates unavailable.", 25, 24, MUTED
    )
    return canvas.image


def latency(summary):
    canvas = chart(
        summary, "Latency and usage", "Mean seconds per positive video, by request stage"
    )
    rows = summary["baselines"]
    stage_lists = [row["systems"].get("stage_mean_sec", {}) for row in rows]
    max_total = max(
        (sum(value or 0 for value in stage.values()) for stage in stage_lists), default=0
    )
    for index, (row, stages) in enumerate(zip(rows, stage_lists)):
        y, x = 245 + 76 * index, 127
        canvas.text(56, y + 6, row["baseline"], 27)
        canvas.draw.rectangle((x, y, x + 725, y + 40), fill="#edf3f3")
        for stage, color in zip(STAGES, COLORS):
            value = stages.get(stage)
            if value and max_total:
                width = value / max_total * 725
                canvas.draw.rectangle((x, y, x + width, y + 40), fill=color)
                x += width
        canvas.text(868, y + 7, num(row["systems"].get("avg_latency_sec")), 23)
    for index, label in enumerate(STAGES.values()):
        x = 54 + (index % 3) * 290
        y = 574 + (index // 3) * 44
        canvas.draw.rectangle((x, y, x + 20, y + 20), fill=COLORS[index])
        canvas.text(x + 32, y - 1, label, 22)
    canvas.table(
        971,
        220,
        ["Run", "Calls / min", "Tokens / min"],
        [[data[0], data[2], data[3]] for data in system_rows(summary)],
        [84, 220, 226],
        [6, 14, 15],
    )
    speedup = summary["systems"]["cache_speedup"]
    canvas.paragraph(
        985,
        510,
        f"B4 cold / warm latency speedup  {num(speedup, 2)}" + ("×" if speedup else ""),
        36,
        24,
    )
    canvas.paragraph(
        985, 585, "— indicates unavailable. Usage covers returned positive videos.", 35, 23, MUTED
    )
    return canvas.image


def timeline(summary):
    data = summary["demo"]
    rows = timeline_rows(summary)
    canvas = chart(
        summary,
        "C6INR.mp4 timeline",
        "Original media time · tIoU shown against the closest ground-truth interval",
        height=max(565, 320 + 107 * len(rows)),
    )
    x, width = 369, 1110
    duration = data["duration_sec"]
    bottom = 259 + 107 * len(rows)
    for tick in range(0, int(duration) + 1, 5):
        tx = x + width * tick / duration
        canvas.draw.line((tx, 221, tx, bottom), fill=GRID, width=2)
        canvas.text(tx, 194, f"{tick}s", 22, MUTED, "mt")
    for index, (kind, label, start, end, overlap, confidence, boxes) in enumerate(rows):
        y = 265 + index * 107
        item = (data["ground_truth"] + data["predictions"])[index]
        color = TEAL if kind == "Ground truth" else BLUE
        canvas.text(52, y, kind, 23, color)
        canvas.paragraph(52, y + 31, label, 28, 21)
        left, right = (x + width * item[key] / duration for key in ("start_sec", "end_sec"))
        canvas.draw.rounded_rectangle((left, y, max(left + 4, right), y + 28), radius=7, fill=color)
        canvas.text(
            x,
            y + 43,
            f"{start}–{end}s  ·  tIoU {overlap}  ·  confidence {confidence}  ·  boxes {boxes}",
            23,
            MUTED,
        )
    if not data["predictions"]:
        canvas.text(52, bottom + 40, "No B4 interval available.", 25, MUTED)
    return canvas.image


def related(summary):
    canvas = chart(
        summary,
        "Related work positioning",
        "Capabilities documented by each project · no cross-benchmark accuracy ranking",
        height=745,
    )
    bottom = canvas.table(
        50,
        208,
        METHOD_HEADERS,
        [row[:5] for row in summary["related_work"]],
        [275, 333, 300, 275, 275],
        [22, 27, 25, 22, 22],
        size=24,
    )
    canvas.text(
        52,
        bottom + 26,
        "Unreported indicates the cited paper does not establish the capability.",
        23,
        MUTED,
    )
    return canvas.image


def kpis(summary):
    b4 = summary["baselines"][-1]
    systems = summary["systems"]
    return [
        ("Model", summary["model_id"]),
        ("Videos", str(summary["video_count"])),
        ("Avg mAP", num(b4["avg_map"])),
        ("Boundary MAE (s)", num(b4["boundary_mae_sec"])),
        ("Avg B4 latency (s)", num(systems.get("avg_latency_sec"))),
        ("Peak process RSS (MiB)", num(systems["process_peak_rss_bytes"] / 2**20, 1)),
    ]


def markdown_table(head, rows):
    def format_row(row):
        return "| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |"

    return "\n".join(
        [format_row(head), format_row(["---"] * len(head)), *(format_row(row) for row in rows)]
    )


def html_table(head, rows):
    def tr(tag, row):
        return (
            "<tr>" + "".join(f"<{tag}>{html.escape(str(cell))}</{tag}>" for cell in row) + "</tr>"
        )

    return (
        "<table><thead>"
        + tr("th", head)
        + "</thead><tbody>"
        + "".join(tr("td", row) for row in rows)
        + "</tbody></table>"
    )


def export_reports(summary, output):
    charts = [
        ("b1_b4_comparison.png", comparison(summary)),
        ("latency_tokens.png", latency(summary)),
        ("demo_timeline_C6INR.png", timeline(summary)),
        ("sota_positioning.png", related(summary)),
    ]
    for name, image in charts:
        image.save(output / name, dpi=(300, 300))
    tables = [
        ("KPI summary", ["Metric", "B4 / experiment"], kpis(summary)),
        ("B1–B4 ablation", SCORE_HEADERS, score_rows(summary)),
        (
            "Systems performance",
            ["Baseline", "Mean (s)", "Calls/min", "Tokens/min", "Cache hits"],
            system_rows(summary),
        ),
        (
            "C6INR.mp4 intervals",
            ["Source", "Label", "Start (s)", "End (s)", "Best tIoU", "Confidence", "Boxes"],
            timeline_rows(summary),
        ),
        ("Related work", METHOD_HEADERS, [row[:5] for row in summary["related_work"]]),
        (
            "Failure and coverage cases",
            ["Baseline", "Video", "Observed case"],
            summary["failure_cases"],
        ),
    ]
    sections = "\n\n".join(
        f"## {title}\n\n" + markdown_table(headers, rows) for title, headers, rows in tables
    )
    limitations = "\n".join(f"- {line}" for line in summary["limitations"])
    references = "\n".join(f"- [{row[0]}]({row[5]})" for row in summary["related_work"] if row[5])
    (output / "summary.md").write_text(
        f"# {summary['dataset']}\n\n**{summary['status_label']}**\n\n{sections}\n\n"
        f"## Limitations\n\n{limitations}\n\n## References\n\n{references}\n"
    )
    figures = "".join(
        f'<figure><img alt="{name}" src="data:image/png;base64,'
        + base64.b64encode((output / name).read_bytes()).decode()
        + '"></figure>'
        for name, _ in charts
    )
    table_sections = "".join(
        f"<h2>{title}</h2>" + html_table(headers, rows) for title, headers, rows in tables
    )
    notes = "".join("<li>" + html.escape(line) + "</li>" for line in summary["limitations"])
    links = "".join(
        f'<li><a href="{html.escape(row[5], quote=True)}">{html.escape(row[0])}</a></li>'
        for row in summary["related_work"]
        if row[5]
    )
    (output / "analysis_report.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SHAR · Charades-STA pilot</title>
<style>
@page {{ size: A4; margin: 14mm; }}
body {{ font: 15px/1.5 system-ui, sans-serif; color: #142531; max-width: 1050px; margin: 2rem auto; padding: 0 1rem; }}
strong {{ color: #9d441d; }} h1, h2 {{ font-family: Georgia,serif; break-after: avoid; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }} th, td {{ border-bottom: 1px solid #d4dde0; text-align: left; padding: .5rem; }}
thead {{ background: #edf3f3; }} tr, figure {{ break-inside: avoid; }} figure {{ margin: 1rem 0; }} img {{ width: 100%; }}
@media print {{ body {{ font-size: 10pt; margin: 0; padding: 0; }} figure {{ break-before: auto; }} }}
</style>
<h1>SHAR · {html.escape(summary["dataset"])}</h1><strong>{html.escape(summary["status_label"])}</strong>
{table_sections}<h2>Charts</h2>{figures}<h2>Limitations</h2><ul>{notes}</ul>
<h2>References</h2><ul>{links}</ul></html>
""")
    export_pdf(summary, charts, output / "analysis_report.pdf")


def export_pdf(summary, charts, output):
    pages = []

    def page(title):
        canvas = Canvas((1654, 2338))
        canvas.text(84, 65, summary["status_label"], 27, RUST if summary["is_mock"] else TEAL)
        canvas.text(84, 137, title, 59)
        canvas.draw.line((84, 2215, 1570, 2215), fill=GRID, width=2)
        canvas.text(84, 2248, f"SHAR · {summary['dataset']}", 24, MUTED)
        canvas.text(1568, 2248, str(len(pages) + 1), 25, MUTED, "rt")
        pages.append(canvas.image)
        return canvas

    first = page("Charades-STA pilot")
    first.table(84, 243, ["KPI", "B4 / experiment"], kpis(summary), [560, 900], [32, 58], 33)
    first.text(84, 825, "B1–B4 ablation", 38)
    first.table(
        84,
        891,
        SCORE_HEADERS,
        score_rows(summary),
        [130, 208, 155, 155, 155, 140, 270, 245],
        [8, 13, 9, 9, 9, 9, 15, 14],
        27,
    )
    first.text(84, 1325, "Systems performance", 38)
    first.table(
        84,
        1391,
        ["Baseline", "Mean latency (s)", "Calls / min", "Tokens / min", "Cache hits"],
        system_rows(summary),
        [180, 340, 290, 290, 320],
        [10, 18, 16, 16, 16],
        29,
    )
    first.paragraph(
        96,
        1800,
        "— indicates unavailable or inapplicable. Compute peak is scoped to the "
        "experiment process. Per-minute usage covers returned positive-video runs.",
        83,
        30,
        MUTED,
    )

    for title, pair in (
        ("Ablation and systems", charts[:2]),
        ("Timeline and related work", charts[2:]),
    ):
        canvas = page(title)
        y = 244
        for _, image in pair:
            width = 1480
            scaled = image.resize(
                (width, round(image.height * width / image.width)), Image.Resampling.LANCZOS
            )
            if y + scaled.height > 2180:
                canvas = page(title + " (continued)")
                y = 244
            canvas.image.paste(scaled, (84, y))
            y += scaled.height + 36
        if pair[0][0] == "demo_timeline_C6INR.png":
            canvas.paragraph(
                110,
                y,
                "Ground truth is the supplied Charades-STA sentence interval. "
                "Best tIoU compares interval geometry; score matching also requires the label.",
                88,
                29,
                MUTED,
            )

    results = summary["failure_cases"]
    canvas = page("Failure analysis and limitations")
    y = 250
    for item in summary["limitations"]:
        y = canvas.paragraph(96, y, item, 85, 30) + 25
    headers, widths, limits = ["Baseline", "Video", "Observed case"], [170, 288, 1018], [10, 16, 62]
    batch = []
    next_y = y + 64
    for row in results or [["—", "—", "No failure cases recorded"]]:
        height = max(map(len, canvas.cell_lines(row, limits))) * 38 + 26
        if next_y + height > 2165:
            canvas.table(84, y, headers, batch, widths, limits, 29)
            canvas, y, next_y, batch = page("Failure cases (continued)"), 250, 314, []
        batch.append(row)
        next_y += height
    canvas.table(84, y, headers, batch, widths, limits, 29)
    pages[0].save(
        output,
        save_all=True,
        append_images=pages[1:],
        resolution=200,
        quality=94,
        title=summary["dataset"],
        subject=summary["status_label"],
    )
