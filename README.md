# anime-booru-tagger
本地动漫图 **WD-EVA02（ONNX）** 多标签打标：Danbooru 风格标签、`rating` 分桶（全年龄 / 成人 / 待审）、SQLite 记录、按桶导出到 `staging/`、可选 **Gradio** 预览与纠偏。模型与标签表从 **Hugging Face** 缓存在本机，**首次推理会下载约 1.2GB**。
- **Python**：3.10+
- **系统**：Windows 为主说明；依赖均为跨平台库
## 安装
```powershell
cd D:\py\anime-booru-tagger
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]" --default-timeout=120
```
有 **NVIDIA GPU** 时可另装 `onnxruntime-gpu` 替换 CPU 版 `onnxruntime` 以加速。仅 CPU 可用环境变量 `ANIME_BOORU_FORCE_CPU=1` 强制走 CPU 推理。
下载超时：加大 `--default-timeout` 或换 PyPI 镜像后重试。
## 快速开始
1. **（可选）生成配置文件**
   默认模板在包内：`booru_tagger/config.default.yaml`。复制到图库或当前目录并改名 `config.yaml` 即可编辑。
   ```powershell
   # 当前目录生成 config.yaml
   anime-booru-tagger init
   # 指定输出路径（路径含空格请加引号，或用 -o）
   anime-booru-tagger init -o "C:\Users\你\Pictures\Camera Roll\config.yaml"
   ```
2. **对图库批量打标**（将 `D:\pics` 换成你的图片根目录）
   ```powershell
   anime-booru-tagger tag D:\pics -c D:\pics\config.yaml
   ```
   不写 `-c` 则使用包内默认配置合并逻辑（仍可读默认 YAML）。  
   数据库默认写在图库根下：`tagger_state.sqlite3`（可在配置里改 `paths.sqlite_path`）。
   常用参数：
   - `--batch-size 8`：每批张数（显存大可略增）
   - `--retag`：忽略已打标记录，全部重跑
3. **按桶导出到本地 staging**（便于对齐 R2 前缀上传）
   ```powershell
   anime-booru-tagger export-staging D:\pics -c D:\pics\config.yaml
   ```
   目录由配置决定，默认类似：`staging/all-ages`、`staging/adult`、`staging/review`（相对**当前工作目录**，建议在图库根执行或把配置写成绝对路径）。
4. **（可选）上传清单与侧车标签**
   ```powershell
   anime-booru-tagger export-meta D:\pics manifest.jsonl -c D:\pics\config.yaml
   anime-booru-tagger sidecar -r D:\pics -c D:\pics\config.yaml
   ```
5. **图形界面**
   ```powershell
   anime-booru-ui
   ```
   浏览器中连接图库根目录与数据库，可列表、单张预览、修改 bucket 并写回 `verified`。
## 命令一览
| 命令 | 说明 |
|------|------|
| `anime-booru-tagger init [路径]` | 写出 `config.yaml` 模板；路径含空格用引号或 `-o` |
| `anime-booru-tagger tag <图库根>` | 扫描图片并推理写入 SQLite |
| `anime-booru-tagger export-staging <图库根>` | 按 bucket 复制/硬链到 staging |
| `anime-booru-tagger export-meta <图库根> <输出.jsonl>` | 导出 path / r2_key / bucket 等 |
| `anime-booru-tagger sidecar -r <图库根>` | 在图片旁写 `同名.txt` |
| `anime-booru-ui` | 启动 Gradio |
子命令帮助：`anime-booru-tagger --help`、`anime-booru-tagger init --help`。
## 配置要点（`config.yaml`）
- **`model`**：HF 仓库与 ONNX / `selected_tags.csv` 文件名，一般不必改。
- **`thresholds`**：`general` / `character` / `rating` 阈值与 `top_k`。
- **`rating_to_bucket`**：将 `rating:general` 等与目录桶对应；默认 `general`+`sensitive` 归全年龄，`questionable`+`explicit` 归成人。
- **`rating_margin`**：四类 rating 分数 Top1 与 Top2 差距小于此值时标为 **待审（review）**。
- **`paths`**：`sqlite_path`、staging 目录、`r2_prefix_*`（建议与 R2 对象前缀一致）。
- **`export.use_hardlink`**：`true` 时用硬链省空间（勿跨盘）。
完整键说明见 `booru_tagger/config.default.yaml`。
## 与 Cloudflare R2
本地 `staging/` 与配置中的 `r2_prefix_*` 对应后，可用 `rclone`、S3 兼容工具或 Wrangler 按前缀上传；`export-meta` 生成的 `r2_key` 可与实际上传 key 对照。
## Windows 常见问题
- **路径含空格**（如 `Camera Roll`）：PowerShell 中路径加引号，或使用 `init -o "..."`。
- **源码编码**：项目内 `*.py` / `*.yaml` / `*.md` 请用 **UTF-8** 保存。误存为 **UTF-16** 会导致 pip 解析失败或运行期 `UnicodeDecodeError`。
- **退出虚拟环境**：`deactivate`。关闭 Gradio：运行 `anime-booru-ui` 的终端里 `Ctrl+C`。
## 合规说明
自动标签与分桶仅作整理辅助，不能替代当地法律与平台（含 Cloudflare）可接受使用政策；边界内容请人工复核。
## 开发
```powershell
pip install -e ".[dev]"
python -m pytest tests -q
```