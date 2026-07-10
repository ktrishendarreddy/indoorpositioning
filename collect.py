"""
collect.py - Wi-Fi RSSI Data Collection for Indoor Positioning
Windows-compatible using netsh (no extra libraries needed)
"""

import subprocess
import re
import time
import csv
import os
from datetime import datetime


def scan_wifi_networks():
    """Scan for Wi-Fi networks using netsh. Returns {ssid: rssi_dbm}."""
    try:
        result = subprocess.run(
            ['netsh', 'wlan', 'show', 'networks', 'mode=Bssid'],
            capture_output=True, text=True, encoding='utf-8', errors='ignore'
        )
        output = result.stdout
    except Exception as e:
        print(f"Error running netsh: {e}")
        return {}

    networks = {}
    current_ssid = None

    for line in output.split('\n'):
        line = line.strip()

        # Parse: "SSID 1 : MyNetwork"
        ssid_match = re.search(r'SSID \d+ : (.+)', line)
        if ssid_match:
            current_ssid = ssid_match.group(1).strip()
            continue

        # Parse: "Signal : 85%"
        if current_ssid and 'Signal' in line:
            signal_match = re.search(r'Signal\s*:\s*(\d+)%', line)
            if signal_match:
                percentage = int(signal_match.group(1))
                # Convert percentage to approximate dBm
                # Maps: 100% → -50 dBm, 50% → -75 dBm, 0% → -100 dBm
                rssi = int((percentage / 2) - 100)

                # If same SSID has multiple BSSIDs, keep the strongest
                if current_ssid not in networks or rssi > networks[current_ssid]:
                    networks[current_ssid] = rssi

    return networks


def main():
    print("=" * 55)
    print("  Wi-Fi RSSI Data Collection")
    print("=" * 55)

    os.makedirs('data', exist_ok=True)

    # Initial scan
    print("\nScanning for Wi-Fi networks...")
    networks = scan_wifi_networks()

    if not networks:
        print("\nNo networks found. Make sure Wi-Fi is turned ON.")
        return

    print(f"\nFound {len(networks)} network(s):")
    for ssid, rssi in sorted(networks.items(), key=lambda x: x[1], reverse=True):
        print(f"  {ssid:20s}  {rssi} dBm")

    # Choose which networks to track
    print("\nWhich networks do you want to track?")
    print("Enter SSID names separated by commas, or type ALL:")
    choice = input("> ").strip()

    if choice.upper() == 'ALL':
        tracked_ssids = list(networks.keys())
    else:
        tracked_ssids = [s.strip() for s in choice.split(',')]

    # Filter to only SSIDs that actually exist
    valid_ssids = [s for s in tracked_ssids if s in networks]
    if not valid_ssids:
        print("None of those SSIDs were found. Exiting.")
        return

    print(f"\nTracking: {', '.join(valid_ssids)}")

    # Zone label
    zone = input("\nWhat zone are you standing in? (e.g., A1, B2, C3): ").strip().upper()
    if not zone:
        print("Zone cannot be empty.")
        return

    # Collection settings
    try:
        num_samples = int(input("How many samples? (recommended: 100-200): ").strip())
    except ValueError:
        num_samples = 100

    try:
        interval = float(input("Seconds between samples? (recommended: 0.5): ").strip())
    except ValueError:
        interval = 0.5

    # Create CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"data/wifi_data_{zone}_{timestamp}.csv"

    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(valid_ssids + ['label', 'timestamp'])

    print(f"\nCollecting {num_samples} samples for zone '{zone}'...")
    print("Tip: Face different directions while collecting.\n")
    print("Press Ctrl+C to stop early.\n")

    collected = 0
    try:
        for i in range(num_samples):
            networks = scan_wifi_networks()
            row = []
            for ssid in valid_ssids:
                rssi = networks.get(ssid, -100)  # Default if not seen
                row.append(rssi)

            row.append(zone)
            row.append(datetime.now().isoformat())

            with open(filename, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)

            collected += 1

            if (i + 1) % 10 == 0:
                status = " | ".join([f"{s}: {networks.get(s, -100)} dBm" for s in valid_ssids])
                print(f"  [{i+1:3d}/{num_samples}]  {status}")

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\nStopped early.")

    print(f"\n{'='*55}")
    print(f"Done! Saved {collected} samples to:")
    print(f"  {filename}")
    print(f"{'='*55}")

    # Show summary
    with open(filename, 'r') as f:
        rows = list(csv.DictReader(f))
        print(f"\nSummary for zone {zone}:")
        for ssid in valid_ssids:
            values = [int(r[ssid]) for r in rows if r[ssid] != '-100']
            if values:
                avg = sum(values) / len(values)
                print(f"  {ssid}: avg = {avg:.1f} dBm  (from {len(values)} readings)")


if __name__ == '__main__':
    main()
