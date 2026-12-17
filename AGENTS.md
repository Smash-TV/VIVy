# VIVy 公开版维护约定

这是公开整理副本，不是原始冻结证据包。原冻结版保持只读。

人格理论以 docs/personality_core/人格内核VIVY.xmind 为入口；CAPS 为主运行框架，效价—唤醒为唯一可写连续情绪内核，外部评估不得反向驱动状态。原创角色只替换表达、身份示例与词表，不改变理论取舍。

公开角色设定见 docs/原创人设_澄音.md；内核不会自动加载该文档。不得重新导入旧角色设定、原始交互数据、日志或历史结果。不得用旧实验结果证明新角色效果。gwen_agent 是保留的自有工程接口名称。

代码在 src/，测试在 tests/，配置在 configs/，文档在 docs/。代码修改后更新 docs/VIVy.md，运行 pytest tests，并重新生成与验证公开副本哈希。

公开包 utils.py 仅负责内核所需的项目、配置、数据、临时输出和结果路径；原宿主集成路径已移除。

## 第二版神经混合实验（2026.12.17）

- 第一版保留在 `src/gwen_agent/`。第二版 `src/vivy_neural/core/` 只通过 `step_personality` 推进统一状态。两个入口独立运行，禁止把第二版推理写入第一版数据库。
- `src/vivy_neural/modules/` 放评价解析、多任务感知、冻结快照校验、LoRA 和融合门。对话只能依原话、对象和置信度校准突发与脆弱。入口和依赖见 [神经混合方案](docs/神经混合方案.md)。
- `src/vivy_neural/utils/paths.py` 管理路径。训练只读 train 和 val，示例用 `tests/fixtures/neural/` 的原创合成行。禁止提交原文、访问凭据、个人数据、快照、模型权重与实验日志。
- 从源码根目录执行 `python -m pip install -e ".[neural,test]"`、`python scripts/neural_demo.py` 和 `python -m pytest tests`。发布前执行 `python scripts/generate_manifest.py` 与 `python scripts/verify_snapshot.py`。

- [哈克短剧](docs/jim-hacker/README.md)只使用独立的示例身份和伦敦时区。台词与初始评价是预设输入。改动示例时，用封版权重复核 `configs/jim_hacker_demo.json` 的两项校准读数，并核对分镜和末轮对照。
