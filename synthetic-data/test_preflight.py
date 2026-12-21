import unittest
from unittest.mock import AsyncMock, patch

import preflight


class PreflightTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_models_skip_podman(self):
        with patch.object(preflight, "probe_model", side_effect=ConnectionError), patch.object(
            preflight, "probe_podman", new_callable=AsyncMock
        ) as podman, self.assertLogs("collection"), self.assertRaises(ConnectionError):
            await preflight.preflight({}, ["dead"], "gateway", {})
        podman.assert_not_awaited()

    async def test_failed_probe_stops_preflight_even_with_another_engine(self):
        row = {"container_image": "task-image"}
        with patch.object(preflight, "probe_model", side_effect=[ConnectionError(), None]), patch.object(
            preflight, "probe_podman", new_callable=AsyncMock
        ) as podman, self.assertLogs("collection"):
            with self.assertRaises(ConnectionError):
                await preflight.preflight({}, ["dead", "healthy"], "gateway", row)
        podman.assert_not_awaited()

    async def test_failed_podman_blocks_generation(self):
        with patch.object(preflight, "probe_model", new_callable=AsyncMock), patch.object(
            preflight, "probe_podman", side_effect=RuntimeError("marker failure")
        ), self.assertRaisesRegex(RuntimeError, "marker failure"):
            await preflight.preflight({}, ["healthy"], "gateway", {"container_image": "example"})
