#!/bin/sh
# Start x11vnc only with a password (VNC_PASSWORD). Without one the display stays private: log why and exit 0,
# which supervisord treats as an expected exit and does not restart.
if [ -z "$VNC_PASSWORD" ]; then
    echo "x11vnc: VNC_PASSWORD is not set, so VNC (5900) and noVNC (6080) stay off." >&2
    exit 0
fi
PASSWD_FILE=$(mktemp /tmp/x11vnc-passwd.XXXXXX)
x11vnc -storepasswd "$VNC_PASSWORD" "$PASSWD_FILE" >/dev/null 2>&1
exec /usr/bin/x11vnc -display :99 -forever -shared -rfbport 5900 -rfbauth "$PASSWD_FILE" -xkb
