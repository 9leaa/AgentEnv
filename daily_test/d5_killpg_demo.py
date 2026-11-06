# d5_killpg_demo.py：只杀子进程 vs 杀整个进程组，孙进程会不会残留
import os, signal, subprocess, sys, time

# 模型写的代码：自己再起一个孙进程（sleep 30），然后自己也卡住
CODE = r'''
import subprocess, sys, time
g = subprocess.Popen(["sleep", "30"])
print(g.pid, flush=True)
time.sleep(60)
'''

def alive(pid):
    try:
        os.kill(pid, 0)          # 信号 0：不真的发信号，只检查进程还在不在
    except ProcessLookupError:
        return False
    # 已退出但没被回收会变僵尸（状态 Z），不算活着
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")

def run(mode):
    child = subprocess.Popen([sys.executable, "-I", "-c", CODE],
                             stdout=subprocess.PIPE, text=True, start_new_session=True)
    gpid = int(child.stdout.readline())
    print(f"[{mode}] 子进程 pid={child.pid}  孙进程 pid={gpid}  进程组={os.getpgid(child.pid)}  孙进程的进程组={os.getpgid(gpid)}")
    if mode == "只杀子进程":
        child.kill()                          # 等价于 os.kill(child.pid, SIGKILL)
    else:
        os.killpg(child.pid, signal.SIGKILL)  # 杀整个进程组
    child.wait()
    time.sleep(0.3)
    print(f"[{mode}] 子进程还活着? {child.poll() is None}   孙进程还活着? {alive(gpid)}")
    if alive(gpid):
        os.kill(gpid, signal.SIGKILL)         # 演示完把残留清掉
        print(f"[{mode}] （演示结束，手动清掉了残留的孙进程）")

run("只杀子进程")
print()
run("杀进程组")
