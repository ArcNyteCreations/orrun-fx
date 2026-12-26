#!/bin/bash
# Sight-only driver for an Orrun FX judge. Usage: drive.sh <display-number> <command> [args]
#   start | stop | shot <name> | click X Y | dclick X Y | rclick X Y | move X Y | drag X1 Y1 X2 Y2 [right]
#   resize W H | key <combo e.g. ctrl+k, Escape, shift+a> | type <text> | scroll X Y up|down [n] | wait SECONDS
N=$1; shift; CMD=$1; shift
export DISPLAY=:$N
DIR=/tmp/judges/d$N; mkdir -p $DIR/shots
case $CMD in
  start)
    Xvfb :$N -screen 0 1920x1080x24 >/dev/null 2>&1 & sleep 1.5
    cd /home/user/orrun-fx; [ -f /home/user/venv-fx/bin/activate ] && . /home/user/venv-fx/bin/activate
    # judges look at form in Solid MatCap Clay with cavity and outline (Tora, Dec 12), where the build has it
    SHADE=""; grep -q -- '"--shading"' src/orrunfx/app/__main__.py && SHADE="--shading ${JUDGE_SHADING:-matcap:Clay}"
    # Stage vs Classic (S7 gate): `start stage|classic` or JUDGE_LAYOUT, where the build has --layout
    LAYOUT=""; L="${1:-$JUDGE_LAYOUT}"; [ -n "$L" ] && grep -q -- '"--layout"' src/orrunfx/app/__main__.py && LAYOUT="--layout $L"
    export XDG_CONFIG_HOME=$DIR/config HOME=$DIR/home WARP_CACHE_PATH=/tmp/judges/warp-cache QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=1 ORRUNFX_MSAA=0 ORRUNFX_SUPERSAMPLE=0
    AG="--no-agents"; [ -n "$JUDGE_TEXT" ] && AG=""  # text-first judges read the screen through the live link (dump_ui)
    nohup python -m orrunfx.app $AG $SHADE $LAYOUT > $DIR/app.log 2>&1 &
    echo $! > $DIR/app.pid
    for i in $(seq 1 60); do sleep 1; xdotool search --onlyvisible --name "orrastra|orrun" >/dev/null 2>&1 && break; done
    sleep 3; WID=$(xdotool search --onlyvisible --name "orrastra|orrun" | head -1)
    xdotool windowmove $WID 0 0 windowsize $WID 1920 1080 windowfocus $WID 2>/dev/null; sleep 3  # settle; give it keyboard focus (no window manager here)
    echo started; bash "$0" $N shot start ;;
  stop) # close like a person (window close -> closeEvent removes the autosave), then make sure it is gone
        WID=$(xdotool search --onlyvisible --name "orrastra|orrun" 2>/dev/null | head -1)
        [ -n "$WID" ] && xdotool windowclose $WID 2>/dev/null; sleep 3
        kill $(cat $DIR/app.pid) 2>/dev/null; sleep 1
        rm -f $DIR/home/.local/state/{orrastra,orrun-fx}/autosave/session-*.json  # a harness stop is not a crash
        pkill -f "Xvfb :$N " ; echo stopped ;;
  shot)
    NAME=${1:-shot}; F=$DIR/shots/$(date +%H%M%S)-$NAME.png
    import -window root $F 2>/dev/null; echo "$F" ;;
  dump) # the visible UI as text (dump_ui over the live link; start with JUDGE_TEXT=1)
        F=$(find $DIR/config $DIR/home -name live.json 2>/dev/null | head -1)
        [ -z "$F" ] && { echo "no live link: start with JUDGE_TEXT=1"; exit 1; }
        python3 - "$F" <<'PY'
import json, sys, urllib.request
d = json.load(open(sys.argv[1]))
req = urllib.request.Request(f"http://127.0.0.1:{d['port']}/call", data=json.dumps({"name": "dump_ui", "args": {"at": True}}).encode(),
                             headers={"Authorization": "Bearer " + d["token"], "Content-Type": "application/json"})
out = json.load(urllib.request.urlopen(req, timeout=60))
print(out.get("result", {}).get("text") if out.get("ok") else out)
PY
        ;;
  shot1k) # a checkpoint picture at 1024 px wide (text-first judges)
    NAME=${1:-shot}; F=$DIR/shots/$(date +%H%M%S)-$NAME.png; mkdir -p $DIR/shots
    import -window root $F && convert $F -resize 1024x $F && echo $F ;;
  click) xdotool mousemove $1 $2 sleep 0.15 click 1; sleep 0.6; echo ok ;;
  dclick) xdotool mousemove $1 $2 sleep 0.15 click --repeat 2 1; sleep 0.6; echo ok ;;
  rclick) xdotool mousemove $1 $2 sleep 0.15 click 3; sleep 0.6; echo ok ;;
  move) xdotool mousemove $1 $2; sleep 1.2; echo ok ;;
  drag) B=1; [ "$5" = right ] && B=3
        xdotool mousemove $1 $2 mousedown $B sleep 0.2 mousemove $(( ($1+$3)/2 )) $(( ($2+$4)/2 )) sleep 0.2 \
          mousemove $3 $4 sleep 0.2 mouseup $B; sleep 0.6; echo ok ;;
  key) xdotool key --delay 80 "$@"; sleep 0.6; echo ok ;;
  type) xdotool type --delay 40 "$*"; sleep 0.4; echo ok ;;
  scroll) B=4; [ "$3" = down ] && B=5; xdotool mousemove $1 $2 click --repeat ${4:-3} $B; sleep 0.5; echo ok ;;
  resize) WID=$(xdotool search --onlyvisible --name "orrastra|orrun" | head -1); xdotool windowsize $WID $1 $2; sleep 1; echo ok ;;
  wait) sleep $1; echo ok ;;
  *) echo "unknown command $CMD"; exit 1 ;;
esac
