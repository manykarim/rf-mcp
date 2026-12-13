#!/bin/sh
# noVNC only proxies to x11vnc, which asks for VNC_PASSWORD; without a password both stay off.
if [ -z "$VNC_PASSWORD" ]; then
    echo "novnc: VNC_PASSWORD is not set, so noVNC (6080) stays off." >&2
    exit 0
fi
exec /usr/bin/websockify --web=/usr/share/novnc/ 6080 localhost:5900
