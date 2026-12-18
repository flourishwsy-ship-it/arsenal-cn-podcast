# 阿森纳英文播客 → 中文全自动播客流水线

零人工介入、新增花费 ¥0：每天北京时间 06:30 由 GitHub Actions 自动抓取阿森纳 3 大核心英文播客，调用 Gemini 免费 API 结合《阿森纳专属词典》生成 3,500–4,500 字中文双人剧本，发布至 `latest.md`；07:30 由 Muse 自动读取并直喂配音，保存至个人 Spotify 收听。

## 5 分钟上线步骤（仅首次配置，配完彻底甩手）

1. **申请免费 Gemini API Key**
   - 打开 Google AI Studio，点击 **Create API key**，复制生成的 Key。
2. **推送本仓库到 GitHub**
   - 在 GitHub 新建一个仓库（例如 `arsenal-cn-podcast`），把本目录 push 上去。
3. **填入 Secrets**
   - 进入仓库 `Settings -> Secrets and variables -> Actions -> New repository secret`：
     - 必填：`GEMINI_API_KEY` = 你刚申请的 Key
     - 可选：`SECRET_FEED_PATH` = 填一个随机字母数字路径（如 `gunners-8f3k2a`，防止别人猜到你的 `latest.md` 地址；不填则默认为 `arsenal-cn-feed`）
4. **开启 GitHub Pages**
   - 进入仓库 `Settings -> Pages`：
     - `Source` 选 `Deploy from a branch`
     - `Branch` 选 `main`，文件夹选 `/docs`，点击 `Save`。
   - 等 1 分钟后，你的链接就是：
     `https://<你的GitHub用户名>.github.io/<仓库名>/<SECRET_FEED_PATH或arsenal-cn-feed>/latest.md`
5. **一键首期试跑 + 对接 Muse**
   - 在 GitHub 仓库点击 `Actions -> Daily Arsenal CN Script -> Run workflow`（勾选 `force_latest`），约 2 分钟后即可生成第一期 `latest.md`。
   - 打开 `docs/muse_setup_prompt.md`，把里面的指令复制发给 Muse，完成最后一步对接！
