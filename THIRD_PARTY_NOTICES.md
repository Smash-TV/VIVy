# 来源与许可说明

项目代码源自作者自有的 Gwen_Agent，由 Smash-TV 以 MIT 许可发布；原有 LICENSE.source 文本保留作为来源记录。原创角色澄音及本项目自行编写的说明适用根目录 LICENSE。

理论参考文献见 docs/personality_core/4_参考来源.md。参考文献、论文标题和外部链接用于学术归属，不表示本项目拥有被引用作品，MIT 许可不覆盖第三方作品本身。公开包不附带论文全文、影视剧照或第三方模型权重。

运行核心使用 Python 标准库；构建工具 setuptools 和可选测试依赖 pytest 由用户另行安装，各自遵循其原项目许可证。

第二版实验可选用 PyTorch、Transformers、safetensors 及 Windows 时区数据 tzdata，由使用者另行安装。中文编码器为 [Johnson8187/Chinese-Emotion-Small](https://huggingface.co/Johnson8187/Chinese-Emotion-Small)，本仓库只登记固定版本和文件摘要。剧本《雷雨》、第三方模型、分词器及训练权重均未随仓库分发。示例数据为本次编写的合成文本和读数。

[《剩下的一成》](docs/jim-hacker/README.md)是非官方对话演示。虚构角色 Jim Hacker 来自《是，大臣》（Yes Minister），相关角色和原作权利归各自权利人。示例采用原创中文台词与 AI 生成的静态插画，未使用原剧台词或剧照。
