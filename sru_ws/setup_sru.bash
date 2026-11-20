#!/usr/bin/env bash
# 一行 source 即可让两种模式的 launch 都可用：
#   source <仓库>/sru_ws/setup_sru.bash
#   ros2 launch rl_nav_controller sru_local.launch.py   # 单点/VLN 跟随
#   ros2 launch rl_nav_controller sru_global.launch.py  # 全局路径 + 前瞻 + 楼梯
#
# 行为：
#   1. source ROS 2 Humble（可用 ROS_SETUP 覆盖）与可选依赖环境；
#   2. 若 rl_nav_controller 未编译 / 是旧机器拷来的 Python 3.8 产物 / 缺少
#      sru_local.launch.py，则仅在检测到时就地重建该包（不编译整个工作空间）；
#   3. source 正确的 install/setup.bash，并校验 launch 文件可见。
#
# 可选环境变量：
#   ROS_SETUP           ROS 2 setup.bash 路径，默认 /opt/ros/humble/setup.bash
#   SRU_BUILD_WS        强制指定编译/加载的工作空间（默认：元仓库根目录，
#                       独立 clone 时用仓库内 go2w_nav_ros2_ws）
#   SRU_FORCE_BUILD=1   即使已编译也强制重建 rl_nav_controller
#   SRU_PYTHON_DEPS     额外 prepend 到 PYTHONPATH 的目录（如 onnxruntime 隔离安装）
#   UNITREE_SETUP       宇树 DDS 环境脚本，存在则自动 source

_SRU_SETUP_SOURCE="${BASH_SOURCE[0]}"

_sru_setup_main() {
    local script_dir repo_root candidate meta_ws build_ws install_setup launch_file
    local prefix dep_dir ros_setup sru_python

    script_dir="$(cd "$(dirname "$_SRU_SETUP_SOURCE")" && pwd)" || return 1
    repo_root="$(cd "$script_dir/.." && pwd)" || return 1

    # 元仓库布局：<meta>/src/sru-local -> <meta>；否则回退到 ~/agile_nav_ws
    meta_ws=""
    candidate="$(cd "$repo_root/../.." 2>/dev/null && pwd)" || candidate=""
    if [ -n "$candidate" ] && [ -f "$candidate/agile_nav.repos" ]; then
        meta_ws="$candidate"
    elif [ -d "$HOME/agile_nav_ws" ] && [ -f "$HOME/agile_nav_ws/agile_nav.repos" ]; then
        meta_ws="$HOME/agile_nav_ws"
    fi

    if [ -n "${SRU_BUILD_WS:-}" ]; then
        build_ws="$SRU_BUILD_WS"
    elif [ -n "$meta_ws" ]; then
        build_ws="$meta_ws"
    else
        build_ws="$repo_root/go2w_nav_ros2_ws"
    fi
    install_setup="$build_ws/install/setup.bash"
    launch_file="$build_ws/install/rl_nav_controller/share/rl_nav_controller/launch/sru_local.launch.py"

    ros_setup="${ROS_SETUP:-}"
    if [ -z "$ros_setup" ] || [ ! -f "$ros_setup" ]; then
        for candidate in /opt/ros/humble/setup.bash /opt/ros/iron/setup.bash /opt/ros/jazzy/setup.bash /opt/ros/foxy/setup.bash /opt/ros/*/setup.bash; do
            [ -f "$candidate" ] || continue
            ros_setup="$candidate"
            break
        done
    fi
    if [ -z "$ros_setup" ] || [ ! -f "$ros_setup" ]; then
        echo "SRU setup: 找不到 ROS 2 环境（默认 /opt/ros/humble/setup.bash 不存在；可用 ROS_SETUP 指定，例如 ROS_SETUP=/opt/ros/foxy/setup.bash）" >&2
        return 1
    fi
    # shellcheck source=/dev/null
    source "$ros_setup"
    if [ -n "${UNITREE_SETUP:-}" ] && [ -f "$UNITREE_SETUP" ]; then
        # shellcheck source=/dev/null
        source "$UNITREE_SETUP"
    fi

    # onnxruntime 等 Python 依赖的隔离目录（可选），仅对 SRU 进程生效
    dep_dir="${SRU_PYTHON_DEPS:-}"
    if [ -z "$dep_dir" ] && [ -d "$HOME/.local/lib/sru-local-python" ]; then
        dep_dir="$HOME/.local/lib/sru-local-python"
    fi
    if [ -n "$dep_dir" ] && [ -d "$dep_dir" ]; then
        export PYTHONPATH="$dep_dir${PYTHONPATH:+:$PYTHONPATH}"
    fi

    sru_python="${SRU_PYTHON:-/usr/bin/python3}"
    if [ -x "$sru_python" ] && ! "$sru_python" -c 'import onnxruntime' >/dev/null 2>&1; then
        echo "SRU setup: $sru_python 缺少 onnxruntime；请安装或设置 SRU_PYTHON_DEPS" >&2
        return 1
    fi

    # 仅在产物缺失/过期时重建，避免每次 source 都跑 colcon
    local need_build=0 stamp_file
    stamp_file="$build_ws/install/rl_nav_controller/.sru_setup_stamp"
    if [ "${SRU_FORCE_BUILD:-0}" = "1" ]; then
        need_build=1
    elif [ ! -f "$install_setup" ] || [ ! -f "$launch_file" ]; then
        need_build=1
    elif grep -q 'python3\.8' "$build_ws/install/rl_nav_controller/share/rl_nav_controller/hook/pythonpath.sh" 2>/dev/null; then
        need_build=1
    elif [ ! -f "$stamp_file" ]; then
        need_build=1
    elif find "$repo_root/go2w_nav_ros2_ws/src/rl_nav_controller" -type f -newer "$stamp_file" -print -quit 2>/dev/null | grep -q .; then
        need_build=1
    fi

    if [ "$need_build" -eq 1 ]; then
        if ! command -v colcon >/dev/null 2>&1; then
            echo "SRU setup: 需要 colcon 重建 rl_nav_controller，但当前环境找不到 colcon" >&2
            return 1
        fi
        echo "SRU setup: 编译 rl_nav_controller -> $build_ws/install"
        # 旧机器拷来的 build/install 带 Python 3.8 元数据，必须整体替换该包产物
        rm -rf "$build_ws/build/rl_nav_controller" "$build_ws/install/rl_nav_controller"
        ( cd "$build_ws" && colcon build --packages-select rl_nav_controller --symlink-install ) || return 1
        touch "$stamp_file" 2>/dev/null || true
    fi

    # 先加载其余工作空间，再加载 SRU 所在工作空间，保证 rl_nav_controller 不被旧版本覆盖
    if [ -n "$meta_ws" ] && [ "$meta_ws" != "$build_ws" ] && [ -f "$meta_ws/install/setup.bash" ]; then
        # shellcheck source=/dev/null
        source "$meta_ws/install/setup.bash"
    fi
    if [ ! -f "$install_setup" ]; then
        echo "SRU setup: 编译后仍找不到 $install_setup" >&2
        return 1
    fi
    # shellcheck source=/dev/null
    source "$install_setup"

    prefix="$(ros2 pkg prefix rl_nav_controller 2>/dev/null)" || prefix=""
    if [ -z "$prefix" ] || [ ! -f "$prefix/share/rl_nav_controller/launch/sru_local.launch.py" ]; then
        echo "SRU setup: rl_nav_controller 安装不完整（prefix=$prefix）" >&2
        return 1
    fi

    echo "SRU ready: ros2 launch rl_nav_controller sru_local.launch.py | sru_global.launch.py"
}

_sru_setup_main "$@"
_SRU_SETUP_RC=$?
unset -f _sru_setup_main
unset _SRU_SETUP_SOURCE
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    exit "$_SRU_SETUP_RC"
fi
unset _SRU_SETUP_RC
