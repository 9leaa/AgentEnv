from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ['PingFang SC', 'Hiragino Sans GB', 'Arial Unicode MS'] if f in fonts), None)
if not font:
    raise RuntimeError('未找到指定中文字体，请先安装 PingFang SC、Hiragino Sans GB 或 Arial Unicode MS')
plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False, 'savefig.facecolor': '#f7f9fc'})
fig, ax = plt.subplots(figsize=(20, 10.2), dpi=200)
fig.patch.set_facecolor('#f7f9fc')
ax.set(xlim=(0, 20), ylim=(0.8, 11)); ax.axis('off')
orange, blue, green, purple, ink = '#d77a1c', '#2874b5', '#358557', '#7b4fb0', '#263645'

def box(x,y,w,h,title,body,face='#ffffff',edge='#a8b8c7',fontsize=11,ls='-',lw=1.4):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.12',fc=face,ec=edge,lw=lw,ls=ls))
    ax.text(x+w/2,y+h-0.22,title,ha='center',va='top',fontsize=13,fontweight='bold',color=ink)
    ax.text(x+w/2,y+h-0.68,body,ha='center',va='top',fontsize=fontsize,color=ink,linespacing=1.55)

def arrow(points,color,style='-',lw=2.2):
    for a,b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=lw,ls=style,solid_capstyle='round')
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=15,lw=lw,color=color,linestyle=style))

def label(x,y,s,color,ha='center',size=10):
    ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,linespacing=1.35,multialignment='center',
            bbox=dict(boxstyle='round,pad=0.22',fc='#f7f9fc',ec='none',alpha=.98))

ax.text(.5,10.55,'OpenSandbox 单机 Docker 模式',fontsize=23,fontweight='bold',color=ink)
ax.text(.5,10.08,'runtime.type = docker  ·  bridge 网络  ·  直接端点访问',fontsize=12,color='#65798a')
# Components and their responsibilities
box(.3,6.55,2.8,2.55,'verl ToolAgentLoop','BaseTool 子类（拟实现）\ncreate / execute / release\ncalc_reward：本设计中本地计算',face='#eef3fa')
box(3.95,6.35,3.4,2.75,'AgentEnv 执行层（C 组）','D11–16 实现\n全局并发令牌 / 背压\n（Redis，跨 8 个 AgentLoopWorker）\n步级截止时间\n错误分类：infra / timeout / code_error\n→ extra_fields',face='#f6f1fc',edge=purple,fontsize=10,ls='--',lw=1.8)
box(8.2,6.55,2.4,2.55,'Python SDK','Sandbox.create\ncommands.run / code 执行\nsandbox.destroy',face='#eef5ff')
box(11.75,6.55,2.7,2.55,'Lifecycle Server','FastAPI · 127.0.0.1:8080\n（示例配置；代码默认 host 0.0.0.0）\nSQLite：快照等管理记录\n校验请求 / 编排生命周期',face='#fff7ed')
box(15.1,6.55,1.9,2.55,'Docker daemon','创建 / 删除容器\n配置端口与网络\n注入 execd',face='#fff7ed')
box(17.65,6.25,2.1,2.85,'沙箱容器','用户镜像 + 用户进程\nexecd（Go 守护进程）\n/command  ·  /code',face='#eef8ff',edge='#80afd1')
# Lifecycle arrows (via AgentEnv execution layer)
arrow([(3.1,8.45),(3.95,8.45)],orange)
arrow([(7.35,8.45),(8.2,8.45)],orange); label(5.65,9.4,'create / release（经执行层转发）',orange,size=9)
arrow([(10.6,8.5),(11.75,8.5)],orange); label(11.18,9.43,'POST /v1/sandboxes\nGET 状态 / 端点 · DELETE',orange,size=9)
arrow([(14.45,7.82),(15.1,7.82)],orange); label(14.78,8.25,'委托',orange,size=10)
arrow([(17.0,7.82),(17.65,7.82)],orange); label(17.33,9.35,'创建 / 删除',orange,size=9)
# Execution, routed along its own lane
arrow([(3.1,7.2),(3.95,7.2)],blue); label(3.52,6.89,'execute',blue,size=9)
arrow([(7.35,7.2),(8.2,7.2)],blue); label(7.78,6.89,'execute',blue,size=9)
arrow([(9.0,6.55),(9.0,5.6),(19.1,5.6),(19.1,6.25)],blue)
label(13.6,6.03,'请求：映射端口 40000–60000 → /command 或 /code\nexecd 单条命令超时（commands.run 的 timeout 参数）',blue,size=10)
arrow([(18.2,6.25),(18.2,4.75),(9.7,4.75),(9.7,6.55)],blue)
label(13.6,5.03,'输出：SSE 流式返回（执行请求不经过 Lifecycle Server）',blue,size=10)
# Optional egress shown as shared-network policy, not an application proxy hop
box(16.3,2.6,3.3,1.05,'egress sidecar（可选）','与沙箱共用网络 namespace',face='#eff9f0',edge='#85bd95',fontsize=10)
arrow([(19.4,6.25),(19.4,3.65)],green,'--'); label(18.75,4.25,'出站流量\n受策略控制',green,size=9)
arrow([(19.6,3.12),(19.88,3.12),(19.88,2.3)],green,'--'); label(19.6,2.05,'外网',green,size=10)
# Notes
box(.45,2.15,6.65,2.0,'BaseTool 与 SDK（项目设计）','create → Sandbox.create　｜　execute → 执行 API\nrelease → sandbox.destroy　｜　calc_reward → 本地计算\nSDK 默认解析端点并检查就绪；API 也支持轮询状态\n执行层只管调度与分类，单条命令超时沿用 OpenSandbox',face='#ffffff',fontsize=10)
box(7.55,1.95,7.85,2.2,'Docker 安全配置（示例默认值）','drop_capabilities：SYS_ADMIN、NET_ADMIN 等\nno_new_privileges = true　｜　pids_limit = 4096\nseccomp_profile 为空：使用 Docker 默认规则\n可选 [secure_runtime]：gVisor（runsc）/ Kata；Firecracker 仅 K8s\npublish_host：默认 0.0.0.0，共享服务器部署设 127.0.0.1',face='#ffffff',fontsize=10)
ax.text(.48,1.48,'路径：',fontsize=11,fontweight='bold',color=ink)
ax.plot([1.2,1.6],[1.55,1.55],color=orange,lw=3);ax.text(1.7,1.55,'生命周期',va='center',fontsize=10,color=ink)
ax.plot([2.85,3.25],[1.55,1.55],color=blue,lw=3);ax.text(3.35,1.55,'执行与返回',va='center',fontsize=10,color=ink)
ax.plot([4.85,5.25],[1.55,1.55],color=green,lw=3,ls='--');ax.text(5.35,1.55,'可选出网控制',va='center',fontsize=10,color=ink)
ax.text(19.6,1.05,'Python SDK 自带预热池（SandboxPoolAsync），作为对照基线 B；BatchSandbox Pool 仅 Kubernetes',ha='right',fontsize=10,color='#586a79')
fig.subplots_adjust(left=.015,right=.985,top=.975,bottom=.035)
out=Path(__file__).with_name('01_opensandbox_docker_arch.png')
fig.savefig(out,dpi=200)
print(f'{out} | 字体: {font}')
