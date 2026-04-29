#!/usr/bin/env bash
# Interactive CLI for controlling the G1 agent node.
# Run inside the container after sourcing ROS and the workspace.

set -euo pipefail

start_agent() {
    echo ">>> Starting agent loop..."
    ros2 topic pub --once /agent_node/start std_msgs/msg/Empty "{}"
}

stop_agent() {
    echo ">>> Stopping agent loop..."
    ros2 topic pub --once /agent_node/stop std_msgs/msg/Empty "{}"
}

send_command() {
    local cmd="$1"
    echo ">>> Sending: $cmd"
    ros2 topic pub --once /agent_node/user_input std_msgs/msg/String "{data: '$cmd'}"
}

echo "=== G1 Agent CLI ==="
echo "  s = start agent loop"
echo "  x = stop agent loop"
echo "  q = quit"
echo "  : = enter command to send"
echo ""

while true; do
    read -rsn1 key

    case "$key" in
        s) start_agent ;;
        x) stop_agent ;;
        q) stop_agent; echo "Bye."; exit 0 ;;
        :)
            read -r -p ": " cmd
            if [[ -n "$cmd" ]]; then
                send_command "$cmd"
            fi
            ;;
    esac
done
