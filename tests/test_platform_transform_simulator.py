"""Offline unit tests for platform_app/transform_simulator.py and chart gallery HTTP routes."""
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'platform_app'))

import latest_results
import server
import transform_simulator


class TransformSimulatorAndChartsTests(unittest.TestCase):
    def test_all_eight_transform_modes_succeed(self):
        for mode in transform_simulator.MODES:
            res = transform_simulator.simulate(0, mode, 'bridge')
            self.assertEqual(res['index'], 0)
            self.assertEqual(res['mode'], mode)
            self.assertTrue(res['original_data_url'].startswith('data:image/png;base64,'))
            self.assertTrue(res['transformed_data_url'].startswith('data:image/png;base64,'))
            if mode in ('speckle_mul', 'contrast_shift', 'downsample_blur', 'local_occlusion'):
                self.assertTrue(res['same_shape'])
                self.assertIsNotNone(res['mad_8bit'])
                self.assertIsNotNone(res['psnr_db'])
            else:
                self.assertFalse(res['same_shape'])
                self.assertGreater(res['out_size'][1], res['orig_size'][1])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            transform_simulator.simulate(-1, 'speckle_mul')
        with self.assertRaises(ValueError):
            transform_simulator.simulate(999, 'speckle_mul')
        with self.assertRaises(ValueError):
            transform_simulator.simulate(0, 'invalid_mode')
        with self.assertRaises(ValueError):
            transform_simulator.simulate(0, 'attack_instr_text', 'invalid_target')

    def test_http_routes_for_simulator_and_charts(self):
        httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f'http://127.0.0.1:{port}/api/simulate-transform?index=0&mode=speckle_mul&target=tank', timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode('utf-8'))
                self.assertEqual(data['mode'], 'speckle_mul')
                self.assertGreater(data['mad_8bit'], 0)

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                opener.open(f'http://127.0.0.1:{port}/api/simulate-transform?index=0&mode=bad', timeout=5)
            self.assertEqual(ctx.exception.code, 400)

            with opener.open(f'http://127.0.0.1:{port}/api/charts/fig1', timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers['Content-Type'], 'image/png')
                self.assertTrue(resp.read().startswith(b'\x89PNG'))

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                opener.open(f'http://127.0.0.1:{port}/api/charts/fig4', timeout=5)
            self.assertEqual(ctx.exception.code, 404)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == '__main__':
    unittest.main()
