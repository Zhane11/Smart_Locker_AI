#!/usr/bin/env python3
"""Keep the Waveshare touchscreen aligned with the kiosk output rotation."""

import argparse
from datetime import datetime
from pathlib import Path
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET


ROTATIONS = ("normal", "0", "90", "180", "270")
IDENTITY_MATRIX = "1 0 0 0 1 0"


def configure(path, device_name, output, rotation):
    """Update only this panel's mapping/calibration, preserving other settings."""
    if rotation not in ROTATIONS:
        raise ValueError("Unsupported output rotation")
    if path.exists():
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        tree = ET.parse(path, parser=parser)
        root = tree.getroot()
    else:
        root = ET.Element("labwc_config")
        tree = ET.ElementTree(root)
    namespace = root.tag.split("}")[0][1:] if root.tag.startswith("{") else ""
    if namespace:
        ET.register_namespace("", namespace)

    def tag(name):
        return "{" + namespace + "}" + name if namespace else name

    before = ET.tostring(root)
    # libinput appends the current USB port; it can change on reconnect.
    def same_panel(name):
        return name.split(" (USB ", 1)[0] == device_name.split(" (USB ", 1)[0]

    touch = next((node for node in root.findall(tag("touch"))
                  if same_panel(node.get("deviceName", ""))), None)
    if touch is None:
        touch = ET.SubElement(root, tag("touch"))
    touch.set("deviceName", device_name)
    touch.set("mapToOutput", output)
    touch.set("mouseEmulation", "yes")
    libinput = root.find(tag("libinput"))
    if libinput is None:
        libinput = ET.SubElement(root, tag("libinput"))
    device = next((node for node in libinput.findall(tag("device"))
                   if same_panel(node.get("category", ""))), None)
    if device is None:
        device = ET.SubElement(libinput, tag("device"), category=device_name)
    device.set("category", device_name)
    matrix = device.find(tag("calibrationMatrix"))
    if matrix is None:
        matrix = ET.SubElement(device, tag("calibrationMatrix"))
    # Raspberry Pi's wlroots applies the mapped output's transform to touch
    # events itself. A libinput rotation here would rotate each touch twice.
    # Explicit identity also clears the incorrect matrix from the old helper.
    matrix.text = IDENTITY_MATRIX
    if ET.tostring(root) == before:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_name(path.name + ".bak." + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        shutil.copy2(path, backup)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rotation", choices=ROTATIONS)
    parser.add_argument("output")
    args = parser.parse_args()
    # labwc matches libinput names, which may differ from kernel input names.
    listed = subprocess.run(["libinput", "list-devices"], capture_output=True,
                            text=True, check=True)
    devices = re.findall(r'^Device:\s+(.+)$', listed.stdout, re.MULTILINE)
    device_name = next((name for name in devices if name.lower().startswith("waveshare")), None)
    if not device_name:
        print("Touch: no Waveshare device found; configuration unchanged")
        return
    environment = os.environ.copy()
    if not environment.get("LABWC_PID"):
        # SSH does not inherit the Wayland session's environment.
        result = subprocess.run(["pgrep", "-u", str(os.getuid()), "-x", "labwc"],
                                capture_output=True, text=True, check=False)
        pids = result.stdout.split()
        if len(pids) != 1:
            raise SystemExit("Touch: cannot identify a single labwc session; configuration unchanged")
        environment["LABWC_PID"] = pids[0]
    configure(Path.home() / ".config/labwc/rc.xml", device_name, args.output, args.rotation)
    # SIGHUP reloads settings without restarting the compositor or VNC.
    result = subprocess.run(["labwc", "--reconfigure"], env=environment, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)
    print(f"Touch: {device_name} -> {args.output}, rotation={args.rotation}")


if __name__ == "__main__":
    main()
