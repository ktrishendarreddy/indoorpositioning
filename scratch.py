import subprocess
import re

result = subprocess.run(
    ['netsh', 'wlan', 'show', 'networks', 'mode=Bssid'],
    capture_output=True, text=True, encoding='utf-8', errors='ignore'
)
output = result.stdout

networks = {}
current_ssid = None

print("Parsing line by line:")
for line in output.split('\n'):
    line = line.strip()
    
    ssid_match = re.search(r'SSID \d+ : (.+)', line)
    if ssid_match:
        current_ssid = ssid_match.group(1).strip()
        print(f"Matched SSID: '{current_ssid}'")
        continue

    if current_ssid and 'Signal' in line:
        signal_match = re.search(r'Signal\s*:\s*(\d+)%', line)
        if signal_match:
            percentage = int(signal_match.group(1))
            rssi = int((percentage / 2) - 100)
            print(f"  Matched Signal for '{current_ssid}': {percentage}% -> {rssi} dBm")
            networks[current_ssid] = rssi
        else:
            print(f"  FAILED to parse signal from: '{line}'")

print("Final Networks parsed:", networks)
