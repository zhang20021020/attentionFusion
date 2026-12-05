"""Numbered DSM/TOP/GT/prediction comparisons, without additional inference."""

import csv
from functools import lru_cache
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLUMN_TITLES = ('DSM', 'TOP', 'Ground Truth', 'CGGE-Net (Ours)')
LEGEND_LABELS = ('impervious surface', 'building', 'low vegetation',
                 'tree', 'car', 'clutter', 'undefined')


def comparison_windows(shape, patch_size):
    """Match decoder_FPN/train2.py: row-major grid, shifted last windows.

    x is the row coordinate and y is the column coordinate, as in utils.py.
    The counter resets for each tile and starts at one.
    """
    if not isinstance(patch_size, int) or isinstance(patch_size, bool) or patch_size <= 0:
        raise ValueError('Comparison patch_size must be a positive integer.')
    height, width = shape[:2]
    if height < patch_size or width < patch_size:
        raise ValueError('Comparison patch_size cannot exceed either tile dimension.')
    index = 0
    for row in range(0, height, patch_size):
        x = min(row, height - patch_size)
        for col in range(0, width, patch_size):
            y = min(col, width - patch_size)
            index += 1
            yield index, x, y, patch_size, patch_size


@lru_cache(maxsize=8)
def _font(size, bold=False):
    # Matplotlib is already a project dependency; its bundled font also works
    # on headless Linux servers without Windows fonts.
    from matplotlib.font_manager import FontProperties, findfont
    return ImageFont.truetype(findfont(FontProperties(
        family='DejaVu Sans', weight='bold' if bold else 'normal')), size)


def _colorize(labels, palette):
    if labels.ndim == 3:
        return np.asarray(labels[:, :, :3], dtype=np.uint8)
    rgb = np.zeros(labels.shape + (3,), dtype=np.uint8)
    for class_id, color in palette.items():
        rgb[labels == class_id] = color
    return rgb


def _normalized_image(values):
    """Display normalized inputs; never rescale each crop independently."""
    return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)


def _draw_centered(draw, center_x, top, text, font):
    box = draw.textbbox((0, 0), text, font=font)
    draw.text((center_x - (box[2] - box[0]) / 2, top - box[1]),
              text, font=font, fill='black')


def _save_comparison_page(path, dataset, tile_id, rows, palette, patch_size):
    # Keep image pixels intact: headings/identifiers are outside the panels.
    margin, gap, header, label_height, row_gap, footer = 20, 16, 76, 28, 12, 74
    panel_width = max(256, patch_size)
    width = 2 * margin + 4 * panel_width + 3 * gap
    height = header + len(rows) * (label_height + patch_size + row_gap) + footer
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    _draw_centered(draw, width / 2, 12, f'{dataset} | tile {tile_id}', _font(20, True))
    for col, title in enumerate(COLUMN_TITLES):
        _draw_centered(draw, margin + col * (panel_width + gap) + panel_width / 2,
                       45, title, _font(19, True))
    for row_index, (identifier, panels) in enumerate(rows):
        top = header + row_index * (label_height + patch_size + row_gap)
        draw.text((margin, top), identifier, font=_font(17), fill='black')
        for col, panel in enumerate(panels):
            left = margin + col * (panel_width + gap) + (panel_width - patch_size) // 2
            canvas.paste(panel, (left, top + label_height))
    legend_top = height - footer + 12
    cell_width = (width - 2 * margin) / len(LEGEND_LABELS)
    for class_id, name in enumerate(LEGEND_LABELS):
        center = margin + (class_id + 0.5) * cell_width
        draw.rectangle((center - 23, legend_top, center + 23, legend_top + 13),
                       fill=tuple(palette[class_id]), outline='black', width=1)
        _draw_centered(draw, center, legend_top + 22, name, _font(13))
    canvas.save(path, dpi=(300, 300))


def export_test_comparisons(output_dir, dataset, tile_id, top, normalized_dsm,
                            ground_truth, prediction, palette, patch_size=256,
                            rows_per_figure=5, save_individual_patches=True):
    """Export aligned crops from the final whole-tile prediction.

    top and normalized_dsm must be the normalized inputs used in test().
    Ground truth is the original (non-eroded) reference. No model is called.
    Returns the number of exported patches. Extra memory is limited to one page.
    """
    if not isinstance(rows_per_figure, int) or isinstance(rows_per_figure, bool) or rows_per_figure <= 0:
        raise ValueError('Comparison rows_per_figure must be a positive integer.')
    if (top.ndim != 3 or top.shape[2] < 3 or normalized_dsm.ndim != 2
            or prediction.ndim != 2 or ground_truth.ndim not in (2, 3)
            or (ground_truth.ndim == 3 and ground_truth.shape[2] < 3)):
        raise ValueError('Expected HxWx3 TOP, HxW DSM/prediction and RGB or HxW ground truth.')
    shape = prediction.shape
    if any(array.shape[:2] != shape for array in (top, normalized_dsm, ground_truth)):
        raise ValueError('DSM, TOP, ground truth and prediction must be spatially aligned.')
    windows = comparison_windows(shape, patch_size)
    # Validate the first window before creating output files.
    first = next(windows)
    out_dir = Path(output_dir) / f'vis_{patch_size}' / f'{dataset}_test'
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ['id', 'tile_id', 'patch_index', 'x_row', 'y_col', 'height', 'width',
              'comparison_file', 'row_in_figure']
    rows, records = [], []
    exported = 0

    def flush(writer):
        filename = (f'comparison_{tile_id}_p{records[0]["patch_index"]:03d}'
                    f'-p{records[-1]["patch_index"]:03d}.png')
        _save_comparison_page(out_dir / filename, dataset, tile_id, rows, palette, patch_size)
        for position, record in enumerate(records, 1):
            writer.writerow(dict(record, comparison_file=filename, row_in_figure=position))
        rows.clear()
        records.clear()

    with (out_dir / f'index_tile_{tile_id}.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, x, y, h, w in chain((first,), windows):
            identifier = f'{tile_id}_x{x:04d}_y{y:04d}_p{index:03d}'
            region = np.s_[x:x + h, y:y + w]
            panels = (
                Image.fromarray(_normalized_image(normalized_dsm[region])).convert('RGB'),
                Image.fromarray(_normalized_image(top[region][:, :, :3])),
                Image.fromarray(_colorize(ground_truth[region], palette)),
                Image.fromarray(_colorize(prediction[region], palette)),
            )
            if save_individual_patches:
                # Retain the old _rgb suffix for TOP so existing selections match.
                for suffix, panel in zip(('dsm', 'rgb', 'gt', 'pred'), panels):
                    panel.save(out_dir / f'{identifier}_{suffix}.png')
            rows.append((identifier, panels))
            records.append(dict(id=identifier, tile_id=tile_id, patch_index=index,
                                x_row=x, y_col=y, height=h, width=w))
            exported += 1
            if len(rows) == rows_per_figure:
                flush(writer)
        if rows:
            flush(writer)
    return exported
