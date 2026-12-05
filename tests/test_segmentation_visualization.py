"""Regression checks for crop identity and scientifically aligned comparison images."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from segmentation_visualization import comparison_windows, export_test_comparisons


PALETTE = {0: (255, 255, 255), 1: (0, 0, 255), 2: (0, 255, 255),
           3: (0, 255, 0), 4: (255, 255, 0), 5: (255, 0, 0), 6: (0, 0, 0)}


class TestSegmentationVisualization(unittest.TestCase):
    def test_legacy_order_and_shifted_last_windows(self):
        windows = list(comparison_windows((513, 600), 256))
        self.assertEqual([(i, x, y) for i, x, y, _, _ in windows], [
            (1, 0, 0), (2, 0, 256), (3, 0, 344),
            (4, 256, 0), (5, 256, 256), (6, 256, 344),
            (7, 257, 0), (8, 257, 256), (9, 257, 344)])
        self.assertEqual(list(comparison_windows((256, 256), 256)), [(1, 0, 0, 256, 256)])
        self.assertEqual(len(list(comparison_windows((6000, 6000), 256))), 576)

    def test_png_alignment_palette_and_numbered_page_index(self):
        row, col = np.indices((20, 22))
        top_u8 = np.stack((row * 10, col * 10, (row + col) * 5), axis=-1).astype('uint8')
        top = top_u8.astype('float32') / 255
        dsm = (row * 22 + col).astype('float32') / 439
        gt = ((row + col) % 7).astype('uint8')
        prediction = ((row * 2 + col) % 6).astype('uint8')
        lookup = np.array(list(PALETTE.values()), dtype='uint8')
        snapshots = [a.copy() for a in (top, dsm, gt, prediction)]
        with tempfile.TemporaryDirectory() as tmp:
            for dataset, tile in [('Vaihingen', '5'), ('Potsdam', '4_10')]:
                # Test both numeric and RGB ground truth inputs.
                gt_input = gt if dataset == 'Vaihingen' else lookup[gt]
                count = export_test_comparisons(tmp, dataset, tile, top, dsm, gt_input,
                                               prediction, PALETTE, patch_size=16, rows_per_figure=3)
                folder = Path(tmp) / 'vis_16' / f'{dataset}_test'
                self.assertEqual(count, 4)
                with (folder / f'index_tile_{tile}.csv').open(encoding='utf-8') as handle:
                    records = list(csv.DictReader(handle))
                self.assertEqual(len(records), 4)
                self.assertEqual(records[0]['id'], f'{tile}_x0000_y0000_p001')
                self.assertEqual(records[-1]['id'], f'{tile}_x0004_y0006_p004')
                self.assertEqual(records[-1]['row_in_figure'], '1')
                self.assertEqual(records[-1]['comparison_file'], f'comparison_{tile}_p004-p004.png')
                self.assertEqual(len(list(folder.glob('comparison_*.png'))), 2)
                for record in records:
                    x, y = int(record['x_row']), int(record['y_col'])
                    region = np.s_[x:x + 16, y:y + 16]
                    expected = {'rgb': top_u8[region], 'dsm': np.repeat(
                        np.rint(dsm[region] * 255).astype('uint8')[:, :, None], 3, axis=2),
                        'gt': lookup[gt[region]], 'pred': lookup[prediction[region]]}
                    for suffix, pixels in expected.items():
                        with Image.open(folder / f'{record["id"]}_{suffix}.png') as image:
                            self.assertEqual(image.size, (16, 16))
                            self.assertEqual(image.mode, 'RGB')
                            np.testing.assert_array_equal(image, pixels)
                    with Image.open(folder / record['comparison_file']) as page:
                        # Assert that the rasterized figure also has the correct
                        # modality ordering and row alignment, without resampling.
                        top_y = 76 + (int(record['row_in_figure']) - 1) * (28 + 16 + 12) + 28
                        for column, suffix in enumerate(('dsm', 'rgb', 'gt', 'pred')):
                            left = 20 + column * (256 + 16) + (256 - 16) // 2
                            np.testing.assert_array_equal(
                                page.crop((left, top_y, left + 16, top_y + 16)), expected[suffix])
        for original, current in zip(snapshots, (top, dsm, gt, prediction)):
            np.testing.assert_array_equal(original, current)

    def test_comparison_only_and_validation(self):
        top = np.zeros((16, 16, 3), dtype='float32')
        dsm = np.zeros((16, 16), dtype='float32')
        labels = np.zeros((16, 16), dtype='uint8')
        with tempfile.TemporaryDirectory() as tmp:
            export_test_comparisons(tmp, 'Vaihingen', '5', top, dsm, labels, labels,
                                    PALETTE, patch_size=16, save_individual_patches=False)
            self.assertEqual(len(list(Path(tmp).rglob('*.png'))), 1)
            with self.assertRaises(ValueError):
                export_test_comparisons(tmp, 'Vaihingen', '5', top, dsm, labels[:-1], labels,
                                        PALETTE, patch_size=16)
            with self.assertRaises(ValueError):
                export_test_comparisons(tmp, 'Vaihingen', '5', top, dsm, labels, labels,
                                        PALETTE, patch_size=32)
            with self.assertRaises(ValueError):
                export_test_comparisons(tmp, 'Vaihingen', '5', top, dsm, labels, labels,
                                        PALETTE, patch_size=16, rows_per_figure=0)


if __name__ == '__main__':
    unittest.main()
