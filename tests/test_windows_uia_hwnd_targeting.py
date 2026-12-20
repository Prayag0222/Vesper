import unittest
from unittest.mock import patch

from app.tools import windows_uia


class HwndTargetingTests(unittest.TestCase):
    @patch.object(windows_uia, "_invoke_fresh")
    def test_inspection_sends_hwnd_and_pid(self, invoke):
        invoke.return_value = {"window": {"hwnd": 101, "process_id": 77}, "elements": []}
        result = windows_uia.inspect_window("Folder", target_hwnd=101, target_process_id=77)
        self.assertTrue(result["ok"])
        request = invoke.call_args.args[0]
        self.assertEqual((request["target_hwnd"], request["target_process_id"]), (101, 77))

    @patch.object(windows_uia, "_invoke_fresh")
    def test_same_pid_windows_are_individually_addressable(self, invoke):
        invoke.return_value = {"window": {"hwnd": 202, "process_id": 77}, "elements": []}
        windows_uia.inspect_window("Folder", target_hwnd=202, target_process_id=77)
        self.assertEqual(invoke.call_args.args[0]["target_hwnd"], 202)

    @patch.object(windows_uia, "_invoke_fresh", side_effect=windows_uia.UIAutomationError("Window HWND is invalid, stale, or ambiguous"))
    def test_stale_handle_is_rejected(self, invoke):
        with self.assertRaises(windows_uia.UIAutomationError):
            windows_uia.inspect_window("Folder", target_hwnd=101, target_process_id=77)

    @patch.object(windows_uia, "_invoke_fresh", side_effect=windows_uia.UIAutomationError("Window title is ambiguous"))
    def test_title_only_ambiguity_is_rejected(self, invoke):
        with self.assertRaises(windows_uia.UIAutomationError):
            windows_uia.inspect_window("Folder")

    @patch.object(windows_uia, "_invoke_fresh")
    def test_read_value_sends_hwnd_and_pid(self, invoke):
        invoke.return_value = {"control": {}, "verified": True}
        result = windows_uia.read_control_value(
            "Folder", {"name": "Address and search bar"},
            target_hwnd=303, target_process_id=77)
        self.assertTrue(result["ok"])
        request = invoke.call_args.args[0]
        self.assertEqual((request["target_hwnd"], request["target_process_id"]), (303, 77))

    @patch.object(windows_uia, "_invoke")
    def test_lifecycle_action_sends_hwnd_and_pid(self, invoke):
        invoke.return_value = {"action": "focus", "verified": True}
        result = windows_uia.act_on_window(
            "", "focus", target_hwnd=404, target_process_id=77)
        self.assertTrue(result["ok"])
        request = invoke.call_args.args[0]
        self.assertEqual((request["target_hwnd"], request["target_process_id"]), (404, 77))
        self.assertNotIn("window_title", request)

    @patch.object(windows_uia, "_invoke")
    def test_lifecycle_title_ambiguity_is_returned_as_failure(self, invoke):
        invoke.side_effect = windows_uia.UIAutomationError("Window title is ambiguous")
        result = windows_uia.act_on_window("Folder", "close")
        self.assertFalse(result["ok"])
        self.assertIn("ambiguous", result["error"])

    @patch.object(windows_uia, "_invoke", side_effect=windows_uia.UIAutomationError("outcome uncertain"))
    def test_control_action_is_not_redispatched_after_provider_error(self, invoke):
        request = {"operation": "act", "action": "invoke"}
        with self.assertRaisesRegex(windows_uia.UIAutomationError, "outcome uncertain"):
            windows_uia._invoke_fresh(request)
        invoke.assert_called_once_with(request, None)

    @patch.object(windows_uia, "_invoke", side_effect=windows_uia.UIAutomationError("outcome uncertain"))
    def test_window_action_is_not_redispatched_after_provider_error(self, invoke):
        request = {"operation": "window_action", "action": "close"}
        with self.assertRaisesRegex(windows_uia.UIAutomationError, "outcome uncertain"):
            windows_uia._invoke_fresh(request)
        invoke.assert_called_once_with(request, None)


if __name__ == "__main__":
    unittest.main()
