#!/bin/bash
# Cap Radeon VII (0x66af) board power at 100W. Waits up to ~2 min for the device.
for i in $(seq 1 60); do
    for d in /sys/class/drm/card*/device; do
        if [ "$(cat "$d/device" 2>/dev/null)" = "0x66af" ]; then
            for f in "$d"/hwmon/hwmon*/power1_cap; do
                [ -f "$f" ] && echo 100000000 > "$f" 2>/dev/null
            done
            echo auto > "$d/power_dpm_force_performance_level" 2>/dev/null
            echo "powercap: 100W applied on $d"
            exit 0
        fi
    done
    sleep 2
done
echo "powercap: Radeon VII (0x66af) not found, leaving defaults"
exit 0
