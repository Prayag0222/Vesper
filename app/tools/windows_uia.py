"""Windows UI Automation adapter using the built-in .NET UIAutomation APIs.

All PowerShell is static; requests are supplied as JSON on stdin so titles,
locators, and values are never interpolated into executable code.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Any


_SCRIPT = r'''
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
$root = [System.Windows.Automation.AutomationElement]::RootElement
$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
$items = [System.Collections.Generic.List[object]]::new()
$maxRetries = 3
$actionExecuted = $false
$actionExecutedDetail = $null
function Read-Element($element) {
  $c = $element.Current
  $rect = $c.BoundingRectangle
  $left = [double]$rect.Left
  $top = [double]$rect.Top
  $width = [double]$rect.Width
  $height = [double]$rect.Height
  if ([double]::IsNaN($left) -or [double]::IsInfinity($left)) { $left = 0 }
  if ([double]::IsNaN($top) -or [double]::IsInfinity($top)) { $top = 0 }
  if ([double]::IsNaN($width) -or [double]::IsInfinity($width) -or $width -lt 0) { $width = 0 }
  if ([double]::IsNaN($height) -or [double]::IsInfinity($height) -or $height -lt 0) { $height = 0 }
  $item = [ordered]@{
    name = ([string]$c.Name).Substring(0, [Math]::Min(256, ([string]$c.Name).Length)); automation_id = ([string]$c.AutomationId).Substring(0, [Math]::Min(256, ([string]$c.AutomationId).Length))
    control_type = [string]$c.ControlType.ProgrammaticName
    enabled = [bool]$c.IsEnabled; offscreen = [bool]$c.IsOffscreen
    keyboard_focus = [bool]$c.HasKeyboardFocus
    password = [bool]$c.IsPassword; hwnd = [int]$c.NativeWindowHandle
    process_id = [int]$c.ProcessId
    bounds = @{ left=$left; top=$top; width=$width; height=$height }
  }
  try { $item.window_state = [string]$element.GetCurrentPattern([System.Windows.Automation.WindowPattern]::Pattern).Current.WindowVisualState } catch {}
  try {
    $value = [string]$element.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).Current.Value
    $item.value = $value
  } catch {}
  try {
    $item.toggle_state = [string]$element.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Current.ToggleState
  } catch {}
  try {
    $item.selection_state = [bool]$element.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Current.IsSelected
  } catch {}
  try { $item.expanded = [bool]$element.GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern).Current.ExpandCollapseState -eq 'Expanded' } catch {}
  # ScrollPattern properties
  try {
    $sp = $element.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern)
    $item.vertically_scrollable = [bool]$sp.Current.VerticallyScrollable
    $item.horizontally_scrollable = [bool]$sp.Current.HorizontallyScrollable
    $vsp = $sp.Current.VerticalScrollPercent
    $hsp = $sp.Current.HorizontalScrollPercent
    if ($vsp -ne [System.Windows.Automation.ScrollPattern]::NoScroll) { $item.vertical_scroll_percent = [double]$vsp } else { $item.vertical_scroll_percent = -1 }
    if ($hsp -ne [System.Windows.Automation.ScrollPattern]::NoScroll) { $item.horizontal_scroll_percent = [double]$hsp } else { $item.horizontal_scroll_percent = -1 }
    $item.vertical_view_size = [double]$sp.Current.VerticalViewSize
    $item.horizontal_view_size = [double]$sp.Current.HorizontalViewSize
  } catch {}
  return $item
}
function Walk($element, [int]$depth) {
  if ($items.Count -ge $request.limit) { return }
  try { $items.Add((Read-Element $element)) } catch { return }
  if ($depth -ge $request.max_depth) { return }
  try { $child = $walker.GetFirstChild($element) } catch { return }
  while ($null -ne $child -and $items.Count -lt $request.limit) {
    Walk $child ($depth + 1)
    try { $child = $walker.GetNextSibling($child) } catch { break }
  }
}
function Get-Parent-Context($element) {
  try {
    $parent = $walker.GetParent($element)
    if ($parent) {
      $pc = $parent.Current
      return @{ automation_id = [string]$pc.AutomationId; control_type = [string]$pc.ControlType.ProgrammaticName }
    }
  } catch {}
  return @{ automation_id = ""; control_type = "" }
}
function Match-Locator($element, $locator) {
  $c = $element.Current
  $parentCtx = Get-Parent-Context $element
  $ok = (!$locator.automation_id -or $c.AutomationId -ceq [string]$locator.automation_id) -and
        (!$locator.name -or $c.Name -ceq [string]$locator.name) -and
        (!$locator.control_type -or $c.ControlType.ProgrammaticName -ceq [string]$locator.control_type) -and
        (!$locator.parent_automation_id -or $parentCtx.automation_id -ceq [string]$locator.parent_automation_id) -and
        (!$locator.parent_control_type -or $parentCtx.control_type -ceq [string]$locator.parent_control_type)
  return $ok -and ($locator.automation_id -or $locator.name)
}
function Find-Element-With-Retry($window, $locator, $operationType) {
  for ($attempt = 1; $attempt -le $maxRetries; $attempt++) {
    $foundElements = [System.Collections.Generic.List[object]]::new()
    $script:uiaVisited = 0
    function Find-Element-Recursive($element, [int]$depth) {
      if ($depth -gt 20 -or $foundElements.Count -gt 1 -or $script:uiaVisited -ge 5000) { return }
      $script:uiaVisited++
      try {
        if (Match-Locator $element $locator) { $foundElements.Add($element); return }
        $child = $walker.GetFirstChild($element)
        while ($null -ne $child -and $foundElements.Count -lt 2) { Find-Element-Recursive $child ($depth+1); $child = $walker.GetNextSibling($child) }
      } catch [System.Windows.Automation.ElementNotAvailableException] {
        # Stale element - continue search, will retry at outer level if no matches
      } catch {}
    }
    try {
      Find-Element-Recursive $window 0
    } catch [System.Windows.Automation.ElementNotAvailableException] {
      # Window itself became stale
      if ($attempt -lt $maxRetries) { Start-Sleep -Milliseconds 50; continue }
      throw "Window element not available after $maxRetries attempts"
    }
    if ($foundElements.Count -eq 1) {
      return @{ element = $foundElements[0]; reacquired = ($attempt -gt 1); attempt = $attempt }
    }
    if ($foundElements.Count -gt 1) {
      throw "Control locator is ambiguous ($($foundElements.Count) matches)"
    }
    # No matches found - check if window still valid
    try {
      $hwnd = $window.Current.NativeWindowHandle
      $pid = $window.Current.ProcessId
      if ($hwnd -eq 0 -or $pid -eq 0) {
        throw "Window HWND or PID invalid"
      }
    } catch {
      throw "Window no longer accessible"
    }
    if ($attempt -lt $maxRetries) {
      Start-Sleep -Milliseconds 50
    }
  }
  throw "Control not found after $maxRetries attempts"
}
$windows = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
if ($request.operation -eq 'windows') {
  $result = @($windows | ForEach-Object { Read-Element $_ } | Where-Object { $_.hwnd -ne 0 } | Select-Object -First $request.limit)
} else {
  $hasHwnd = $request.PSObject.Properties.Name -contains 'target_hwnd'
  if ($hasHwnd) {
    $targetHwnd = [int64]$request.target_hwnd
    $windowMatches = @($windows | Where-Object { [int64]$_.Current.NativeWindowHandle -eq $targetHwnd })
    if ($targetHwnd -le 0 -or $windowMatches.Count -ne 1) { throw 'Window HWND is invalid, stale, or ambiguous' }
    if (-not ($request.PSObject.Properties.Name -contains 'target_process_id') -or [int]$request.target_process_id -le 0) { throw 'A positive target PID is required with HWND targeting' }
    if ([int]$windowMatches[0].Current.ProcessId -ne [int]$request.target_process_id) { throw 'Window HWND process ownership changed' }
    if ($request.PSObject.Properties.Name -contains 'window_title' -and [string]$windowMatches[0].Current.Name -cne [string]$request.window_title) { throw 'Window HWND title changed' }
  } else {
    $windowMatches = @($windows | Where-Object { $_.Current.Name -ceq [string]$request.window_title })
    if ($request.PSObject.Properties.Name -contains 'target_process_id') {
      $targetPid = [int]$request.target_process_id
      if ($targetPid -gt 0) { $windowMatches = @($windowMatches | Where-Object { $_.Current.ProcessId -eq $targetPid }) }
    }
    if ($windowMatches.Count -gt 1) { throw 'Window title is ambiguous; target_hwnd and target_process_id are required' }
  }
  if ($windowMatches.Count -ne 1) { throw 'Window not found or HWND is stale' }
  $window = $windowMatches[0]
  $windowHwnd = $window.Current.NativeWindowHandle
  $windowPid = $window.Current.ProcessId
  if (-not $windowHwnd -or -not $windowPid) { throw 'Window HWND or PID is invalid' }
  if ($hasHwnd -and ([int64]$windowHwnd -ne $targetHwnd -or [int]$windowPid -ne [int]$request.target_process_id)) { throw 'Window HWND was replaced or process ownership changed' }
  if ($request.operation -eq 'inspect') {
    if ($hasHwnd -and ($window.Current.NativeWindowHandle -ne $targetHwnd -or $window.Current.ProcessId -ne [int]$request.target_process_id)) { throw 'Window HWND was replaced or process ownership changed' }
    Walk $window 0
    $result = @{ window = (Read-Element $window); elements = @($items); truncated = ($items.Count -ge $request.limit) }
  } elseif ($request.operation -eq 'window_action') {
    if ($window.Current.ProcessId -eq [int]$request.owner_process_id -and $request.action -ne 'focus') {
      throw 'VESPER window management is protected'
    }
    $pattern = $window.GetCurrentPattern([System.Windows.Automation.WindowPattern]::Pattern)
    $expected = ''
    switch ([string]$request.action) {
      'focus' { $window.SetFocus() }
      'minimize' { $pattern.SetWindowVisualState([System.Windows.Automation.WindowVisualState]::Minimized); $expected = 'Minimized' }
      'maximize' { $pattern.SetWindowVisualState([System.Windows.Automation.WindowVisualState]::Maximized); $expected = 'Maximized' }
      'restore' { $pattern.SetWindowVisualState([System.Windows.Automation.WindowVisualState]::Normal); $expected = 'Normal' }
      'close' { $pattern.Close(); $result = @{ action = 'close'; submitted = $true; verified = $false }; break }
      default { throw 'Unsupported window action' }
    }
    if ($request.action -ne 'close') {
      Start-Sleep -Milliseconds 100
      $after = Read-Element $window
      $verified = if ($request.action -eq 'focus') { [bool]$after.keyboard_focus } else { $after.window_state -eq $expected }
      $result = @{ action = [string]$request.action; window = $after; verified = [bool]$verified }
    }
  } elseif ($request.operation -eq 'read_value') {
    $findResult = Find-Element-With-Retry $window $request.locator 'read_value'
    $target = $findResult.element
    $current = $target.Current
    if ($current.IsPassword) { throw 'Sensitive password controls cannot be read' }
    $metadata = Read-Element $target
    $result = @{ control = $metadata; verified = $true; reacquired = $findResult.reacquired; attempt = $findResult.attempt }
  } else {
    if ($hasHwnd -and ($window.Current.NativeWindowHandle -ne $targetHwnd -or $window.Current.ProcessId -ne [int]$request.target_process_id)) { throw 'Window HWND was replaced or process ownership changed' }
    if ($window.Current.ProcessId -eq [int]$request.owner_process_id) {
      throw 'VESPER controls are protected from desktop automation'
    }
    $findResult = Find-Element-With-Retry $window $request.locator 'act'
    $target = $findResult.element
    $current = $target.Current
    $toggleBefore = $null
    $vspBefore = -1; $hspBefore = -1
    if ([string]$request.action -like 'scroll_*' -or [string]$request.action -eq 'set_scroll_percent') {
      try {
        $spBefore = $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern)
        $vspBefore = if ($spBefore.Current.VerticallyScrollable -and $spBefore.Current.VerticalScrollPercent -ne [System.Windows.Automation.ScrollPattern]::NoScroll) { [double]$spBefore.Current.VerticalScrollPercent } else { -1 }
        $hspBefore = if ($spBefore.Current.HorizontallyScrollable -and $spBefore.Current.HorizontalScrollPercent -ne [System.Windows.Automation.ScrollPattern]::NoScroll) { [double]$spBefore.Current.HorizontalScrollPercent } else { -1 }
      } catch {}
    }
    if ([string]$request.action -eq 'toggle') {
      try { $toggleBefore = [string]$target.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Current.ToggleState } catch {}
    }
    if ($current.IsPassword) { throw 'Sensitive password controls cannot be automated' }
    if (-not $current.IsEnabled -and $request.action -ne 'focus') { throw 'Control is disabled' }
    $actionExecuted = $false
    try {
      switch ([string]$request.action) {
        'invoke' { $target.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke(); $actionExecuted = $true; $actionExecutedDetail = 'invoked' }
        'set_value' { $target.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).SetValue([string]$request.value); $actionExecuted = $true; $actionExecutedDetail = 'value_set' }
        'select' { $target.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select(); $actionExecuted = $true; $actionExecutedDetail = 'selected' }
        'focus' { $target.SetFocus(); $actionExecuted = $true; $actionExecutedDetail = 'focused' }
        'toggle' { $target.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Toggle(); $actionExecuted = $true; $actionExecutedDetail = 'toggled' }
        'scroll_vertical_small' {
          try { $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern).ScrollVertical([System.Windows.Automation.ScrollAmount]::SmallIncrement); $actionExecuted = $true; $actionExecutedDetail = 'vertical_small_increment' }
          catch { throw 'Vertical scrolling not supported or control not scrollable' }
        }
        'scroll_vertical_large' {
          try { $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern).ScrollVertical([System.Windows.Automation.ScrollAmount]::LargeIncrement); $actionExecuted = $true; $actionExecutedDetail = 'vertical_large_increment' }
          catch { throw 'Vertical scrolling not supported or control not scrollable' }
        }
        'scroll_horizontal_small' {
          try { $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern).ScrollHorizontal([System.Windows.Automation.ScrollAmount]::SmallIncrement); $actionExecuted = $true; $actionExecutedDetail = 'horizontal_small_increment' }
          catch { throw 'Horizontal scrolling not supported or control not scrollable' }
        }
        'scroll_horizontal_large' {
          try { $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern).ScrollHorizontal([System.Windows.Automation.ScrollAmount]::LargeIncrement); $actionExecuted = $true; $actionExecutedDetail = 'horizontal_large_increment' }
          catch { throw 'Horizontal scrolling not supported or control not scrollable' }
        }
        'scroll_to_top' {
          try { $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern).ScrollVertical([System.Windows.Automation.ScrollAmount]::LargeDecrement); $actionExecuted = $true; $actionExecutedDetail = 'scroll_to_top' }
          catch { throw 'Vertical scrolling not supported or control not scrollable' }
        }
        'scroll_to_bottom' {
          try { $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern).ScrollVertical([System.Windows.Automation.ScrollAmount]::LargeIncrement); $actionExecuted = $true; $actionExecutedDetail = 'scroll_to_bottom' }
          catch { throw 'Vertical scrolling not supported or control not scrollable' }
        }
        'scroll_to_left' {
          try { $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern).ScrollHorizontal([System.Windows.Automation.ScrollAmount]::LargeDecrement); $actionExecuted = $true; $actionExecutedDetail = 'scroll_to_left' }
          catch { throw 'Horizontal scrolling not supported or control not scrollable' }
        }
        'scroll_to_right' {
          try { $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern).ScrollHorizontal([System.Windows.Automation.ScrollAmount]::LargeIncrement); $actionExecuted = $true; $actionExecutedDetail = 'scroll_to_right' }
          catch { throw 'Horizontal scrolling not supported or control not scrollable' }
        }
        'set_scroll_percent' {
          try {
            $vp = if ($request.vertical_percent -ne $null) { [double]$request.vertical_percent } else { [System.Windows.Automation.ScrollPattern]::NoScroll }
            $hp = if ($request.horizontal_percent -ne $null) { [double]$request.horizontal_percent } else { [System.Windows.Automation.ScrollPattern]::NoScroll }
            $target.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern).SetScrollPercent($vp, $hp)
            $actionExecuted = $true; $actionExecutedDetail = 'set_scroll_percent'
          }
          catch { throw 'SetScrollPercent not supported or invalid percentage' }
        }
        default { throw 'Unsupported UI Automation action' }
      }
    } catch [System.Windows.Automation.ElementNotAvailableException] {
      # Element became stale AFTER action was sent - action may have executed
      $actionExecuted = $true
      $actionExecutedDetail = 'stale_after_dispatch'
      throw "Element became stale after action dispatch; outcome uncertain"
    } catch {
      throw
    }
    if ($hasHwnd -and ($window.Current.NativeWindowHandle -ne $targetHwnd -or $window.Current.ProcessId -ne [int]$request.target_process_id)) { throw 'Window HWND was replaced or process ownership changed' }
    Start-Sleep -Milliseconds 150
    # Fresh verification - re-read from tree
    $verified = $false
    $verifiedDetail = 'not_verified'
    $freshTarget = $null
    try {
      # Re-find the control for fresh verification
      $verifyResult = Find-Element-With-Retry $window $request.locator 'verify'
      $freshTarget = $verifyResult.element
      if ($request.action -eq 'set_value') {
        try { $observed = $freshTarget.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).Current.Value; $verified = ($observed -ceq [string]$request.value); $verifiedDetail = if ($verified) { 'value_matches' } else { 'value_mismatch' } } catch {}
      } elseif ($request.action -eq 'toggle') {
        try {
          $toggleAfter = [string]$freshTarget.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern).Current.ToggleState
          $verified = ($toggleBefore -ne $toggleAfter)
          $verifiedDetail = if ($verified) { 'state_changed' } else { 'state_unchanged' }
        } catch {}
      } elseif ($request.action -eq 'invoke') {
        # For invoke, we can only verify the control still exists and is responsive
        $verified = $true
        $verifiedDetail = 'control_responsive'
      } elseif ($request.action -eq 'select') {
        try { $verified = [bool]$freshTarget.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Current.IsSelected; $verifiedDetail = if ($verified) { 'selected' } else { 'not_selected' } } catch {}
      } elseif ($request.action -eq 'focus') {
        try { $verified = [bool]$freshTarget.Current.HasKeyboardFocus; $verifiedDetail = if ($verified) { 'focused' } else { 'not_focused' } } catch {}
      } elseif ([string]$request.action -like 'scroll_*' -or [string]$request.action -eq 'set_scroll_percent') {
        # Verify scroll state changed
        try {
          $spAfter = $freshTarget.GetCurrentPattern([System.Windows.Automation.ScrollPattern]::Pattern)
          $vspAfter = if ($spAfter.Current.VerticallyScrollable -and $spAfter.Current.VerticalScrollPercent -ne [System.Windows.Automation.ScrollPattern]::NoScroll) { [double]$spAfter.Current.VerticalScrollPercent } else { -1 }
          $hspAfter = if ($spAfter.Current.HorizontallyScrollable -and $spAfter.Current.HorizontalScrollPercent -ne [System.Windows.Automation.ScrollPattern]::NoScroll) { [double]$spAfter.Current.HorizontalScrollPercent } else { -1 }
          if ([string]$request.action -eq 'set_scroll_percent') {
            $verticalRequested = $request.vertical_percent -ne $null
            $horizontalRequested = $request.horizontal_percent -ne $null
            $vMatches = (!$verticalRequested) -or ($vspAfter -ne -1 -and [Math]::Abs($vspAfter - [double]$request.vertical_percent) -le 0.5)
            $hMatches = (!$horizontalRequested) -or ($hspAfter -ne -1 -and [Math]::Abs($hspAfter - [double]$request.horizontal_percent) -le 0.5)
            $verified = [bool]($vMatches -and $hMatches)
            $verifiedDetail = if ($verified) { 'requested_percent_matches' } else { 'requested_percent_mismatch' }
          } else {
            $vChanged = ($vspBefore -ne -1 -and $vspAfter -ne -1 -and [Math]::Abs($vspAfter - $vspBefore) -gt 0.5)
            $hChanged = ($hspBefore -ne -1 -and $hspAfter -ne -1 -and [Math]::Abs($hspAfter - $hspBefore) -gt 0.5)
            if ($vChanged -or $hChanged) {
              $verified = $true
              $verifiedDetail = if ($vChanged -and $hChanged) { 'both_changed' } elseif ($vChanged) { 'vertical_changed' } else { 'horizontal_changed' }
            } elseif ($vspBefore -eq -1 -and $hspBefore -eq -1) {
            $verified = $false
            $verifiedDetail = 'scroll_percent_unavailable'
            } else {
              $verified = $false
              $verifiedDetail = 'no_measurable_change'
            }
          }
        } catch {
          $verifiedDetail = 'verification_failed'
        }
      }
    } catch {
      $verifiedDetail = 'verification_failed'
    }
    $targetMeta = if ($freshTarget) { Read-Element $freshTarget } else { Read-Element $target }
    $result = @{
      action = [string]$request.action
      target = $targetMeta
      verified = [bool]$verified
      verified_detail = $verifiedDetail
      action_executed = [bool]$actionExecuted
      action_executed_detail = $actionExecutedDetail
      reacquired = $findResult.reacquired
      find_attempt = $findResult.attempt
    }
  }
}
ConvertTo-Json -InputObject $result -Depth 8 -Compress
'''


class UIAutomationError(RuntimeError):
    """The UIA operation was unsupported or could not be completed safely."""


def _is_windows():
    return os.name == "nt"


def _invoke(request: dict[str, Any], cancellation_event=None, timeout: float = 8.0):
    if not _is_windows():
        raise UIAutomationError("Windows UI Automation is available only on Windows")
    if cancellation_event is not None and cancellation_event.is_set():
        raise UIAutomationError("UI Automation cancelled")
    process = subprocess.Popen(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _SCRIPT],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", shell=False,
    )
    stdin = process.stdin
    stdout = process.stdout
    stderr = process.stderr
    if stdin is None or stdout is None or stderr is None:
        process.kill()
        process.wait(timeout=1)
        raise UIAutomationError("UI Automation pipes were unavailable")
    stdout_data, stderr_data = bytearray(), bytearray()
    overflow = [False]

    def drain(stream, target):
        while True:
            chunk = stream.read(4096)
            if not chunk:
                return
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", errors="replace")
            target.extend(chunk)
            if len(target) > 512 * 1024:
                overflow[0] = True
                del target[:-512 * 1024]

    readers = [threading.Thread(target=drain, args=(stdout, stdout_data), daemon=True),
               threading.Thread(target=drain, args=(stderr, stderr_data), daemon=True)]
    for reader in readers:
        reader.start()
    payload = json.dumps(request, ensure_ascii=False)
    deadline = time.monotonic() + timeout
    try:
        stdin.write(payload)
        stdin.close()
        while process.poll() is None:
            if cancellation_event is not None and cancellation_event.is_set():
                process.kill()
                raise UIAutomationError("UI Automation cancelled")
            if time.monotonic() >= deadline:
                process.kill()
                raise UIAutomationError("UI Automation timed out")
            time.sleep(0.025)
        for reader in readers:
            reader.join(timeout=1)
        if overflow[0]:
            raise UIAutomationError("UI Automation response exceeded its size limit")
        stdout = stdout_data.decode("utf-8", errors="replace")
        stderr = stderr_data.decode("utf-8", errors="replace")
        if process.returncode:
            message = stderr.strip().splitlines()[-1:] or ["UI Automation failed"]
            raise UIAutomationError(message[0][:240])
        try:
            return json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise UIAutomationError("UI Automation returned invalid data") from exc
    finally:
        if process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        for reader in readers:
            reader.join(timeout=0.2)


def list_windows(*, cancellation_event=None):
    return {"ok": True, "windows": _invoke({"operation": "windows", "limit": 60}, cancellation_event)}


def _invoke_fresh(request: dict[str, Any], cancellation_event=None, timeout: float = 8.0):
    # Never re-dispatch actions after an uncertain provider failure. The UIA
    # script performs bounded element reacquisition within one action request.
    if request.get("operation") in {"act", "window_action"}:
        return _invoke(request, cancellation_event)
    last_error = None
    for attempt in range(2):
        try:
            return _invoke(request, cancellation_event)
        except UIAutomationError as exc:
            last_error = exc
            if cancellation_event is not None and cancellation_event.is_set():
                raise
            if attempt == 0:
                time.sleep(0.05)
    raise last_error or UIAutomationError("UI Automation provider failure")


def inspect_window(window_title: str = "", *, target_process_id: int = 0,
                   target_hwnd: int = 0, cancellation_event=None):
    title = str(window_title or "").strip()
    if (not target_hwnd and not title) or len(title) > 512:
        return {"ok": False, "error": "A bounded window title or HWND is required"}
    request = {"operation": "inspect", "limit": 60, "max_depth": 8}
    if title:
        request["window_title"] = title
    if target_hwnd:
        if target_hwnd <= 0 or target_process_id <= 0:
            return {"ok": False, "error": "A positive HWND and PID are required"}
        request["target_hwnd"] = int(target_hwnd)
    if target_process_id:
        request["target_process_id"] = int(target_process_id)
    result = _invoke_fresh(request, cancellation_event)
    return {"ok": True, **result}


def act_on_control(window_title: str, locator: dict, action: str, value: str = "",
                   *, target_process_id: int = 0, cancellation_event=None,
                   vertical_percent: float = None, horizontal_percent: float = None,
                   target_hwnd: int = 0):
    allowed_actions = {
        "invoke", "set_value", "select", "focus", "toggle",
        "scroll_vertical_small", "scroll_vertical_large",
        "scroll_horizontal_small", "scroll_horizontal_large",
        "scroll_to_top", "scroll_to_bottom", "scroll_to_left", "scroll_to_right",
        "set_scroll_percent"
    }
    if action not in allowed_actions:
        return {"ok": False, "error": "Unsupported UI Automation action"}
    title = str(window_title or "").strip()
    if (not title and not target_hwnd) or len(title) > 512 or not isinstance(locator, dict):
        return {"ok": False, "error": "A window title and control locator are required"}
    clean_locator = {key: str(locator.get(key) or "")[:256]
                     for key in ("automation_id", "name", "control_type",
                                 "parent_automation_id", "parent_control_type")}
    if not (clean_locator["automation_id"] or clean_locator["name"]):
        return {"ok": False, "error": "Locator must include an AutomationId or exact name"}
    if action == "set_value" and (not isinstance(value, str) or len(value) > 8192):
        return {"ok": False, "error": "Control value exceeds its limit"}
    if action == "set_scroll_percent":
        if vertical_percent is not None:
            if not isinstance(vertical_percent, (int, float)) or not (0 <= vertical_percent <= 100):
                return {"ok": False, "error": "vertical_percent must be a float between 0 and 100"}
        if horizontal_percent is not None:
            if not isinstance(horizontal_percent, (int, float)) or not (0 <= horizontal_percent <= 100):
                return {"ok": False, "error": "horizontal_percent must be a float between 0 and 100"}
        if vertical_percent is None and horizontal_percent is None:
            return {"ok": False, "error": "set_scroll_percent requires vertical_percent or horizontal_percent"}
    request = {"operation": "act", "owner_process_id": os.getpid(), "locator": clean_locator,
               "action": action, "value": value}
    if title:
        request["window_title"] = title
    if target_hwnd:
        if target_hwnd <= 0 or target_process_id <= 0:
            return {"ok": False, "error": "A positive HWND and PID are required"}
        request["target_hwnd"] = int(target_hwnd)
    if vertical_percent is not None:
        request["vertical_percent"] = float(vertical_percent)
    if horizontal_percent is not None:
        request["horizontal_percent"] = float(horizontal_percent)
    if target_process_id:
        request["target_process_id"] = int(target_process_id)
    try:
        result = _invoke_fresh(request, cancellation_event)
        if action.startswith("scroll_") or action == "set_scroll_percent":
            if not result.get("verified", False):
                detail = str(result.get("verified_detail") or "scroll_state_unverified")
                return {"ok": False, "error": f"Scroll action was not verified: {detail}", **result}
        return {"ok": True, **result}
    except UIAutomationError as exc:
        return {"ok": False, "error": str(exc)[:240]}


def read_control_value(window_title: str = "", locator: dict = None, *, target_process_id: int = 0,
                       target_hwnd: int = 0, cancellation_event=None):
    title = str(window_title or "").strip()
    if (not title and not target_hwnd) or len(title) > 512 or not isinstance(locator, dict):
        return {"ok": False, "error": "A window title or HWND and control locator are required"}
    clean_locator = {key: str(locator.get(key) or "")[:256]
                     for key in ("automation_id", "name", "control_type",
                                 "parent_automation_id", "parent_control_type")}
    if not (clean_locator["automation_id"] or clean_locator["name"]):
        return {"ok": False, "error": "Locator must include an AutomationId or exact name"}
    request = {"operation": "read_value", "locator": clean_locator}
    if title:
        request["window_title"] = title
    if target_hwnd:
        if target_hwnd <= 0 or target_process_id <= 0:
            return {"ok": False, "error": "A positive HWND and PID are required"}
        request["target_hwnd"] = int(target_hwnd)
    if target_process_id:
        request["target_process_id"] = int(target_process_id)
    try:
        result = _invoke_fresh(request, cancellation_event)
        return {"ok": True, **result}
    except UIAutomationError as exc:
        return {"ok": False, "error": str(exc)[:240]}


def act_on_window(window_title: str = "", action: str = "", *, target_process_id: int = 0,
                  target_hwnd: int = 0, cancellation_event=None):
    if action not in {"focus", "minimize", "maximize", "restore", "close"}:
        return {"ok": False, "error": "Unsupported window action"}
    title = str(window_title or "").strip()
    if (not title and not target_hwnd) or len(title) > 512:
        return {"ok": False, "error": "A bounded window title or HWND is required"}
    request = {"operation": "window_action",
               "owner_process_id": os.getpid(), "action": action}
    if title:
        request["window_title"] = title
    if target_hwnd:
        if target_hwnd <= 0 or target_process_id <= 0:
            return {"ok": False, "error": "A positive HWND and PID are required"}
        request["target_hwnd"] = int(target_hwnd)
    if target_process_id:
        request["target_process_id"] = int(target_process_id)
    try:
        result = _invoke(request, cancellation_event)
        return {"ok": True, **result}
    except UIAutomationError as exc:
        return {"ok": False, "error": str(exc)[:240]}
