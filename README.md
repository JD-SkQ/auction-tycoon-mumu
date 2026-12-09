# 拍卖大亨 · MuMu 自动对局

《绝区零》拍卖大亨的 Windows 控制台，支持大众场和新贵场。仓库提供运行源码、两场模型、离线训练工具与匿名结构化数据。

## 运行

从 [GitHub Releases](https://github.com/JD-SkQ/auction-tycoon-mumu/releases) 下载随附环境的预览包，解压后双击 `Start.cmd`。先启动已安装的 MuMu，在控制台检测连接。

从源码运行需要 Windows x64 和 Python 3.12。用 PowerShell 在仓库目录执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Start.cmd
```

使用源码时，可手动进入「拍卖大亨」大厅再点击开始。自动从游戏主页打开活动和识别藏品图案需要视觉模板，可从已安装的同版预览包取出 `assets` 下的入口与图案模板放到源码目录的 `assets` 中。

## 模型训练

离线训练可以直接读取 [匿名对局数据](data/README.md)。`mumu_generic_selfplay.py` 支持四人自博弈、角色技能、线索选择、现有权重续训和独立留出验证。`mumu_training_data.py` 可从本地观测和结算盘面审计结果导出同格式数据。其他评估工具可用 `--help` 查看输入和选项。

例如，用新贵场发布权重做一轮小规模续训。

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
.\.venv\Scripts\python.exe mumu_generic_selfplay.py --dataset data/elite.json --room-prices data/elite-rules.json --maximize-profit --skills-and-clue-purchases --episodes 24 --repeat 4 --clue-paired-episodes 0 --initial-model models/新贵场.pt --model runs/elite-check.pt --output runs/elite-check.json
```

大众场可改用 `data/public.json`、`data/public-rules.json` 和 `models/大众场.pt`。移除 `--initial-model` 可从头训练。训练结果保存到 `runs`，`models` 中的发布权重由控制台读取。

## 许可

- 项目源码与训练工具使用 [PolyForm Noncommercial 1.0.0](LICENSE)。
- 匿名数据与项目模型使用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。署名使用 [JD-SkQ](https://github.com/JD-SkQ)。
- 第三方依赖和游戏素材沿用各自的权利与许可。[许可声明](NOTICE)
