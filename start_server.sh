#!/usr/bin/env bash

# 安装 NLTK 资源（Render 每次部署都会运行）
# 确保在启动应用前下载所需的 NLTK 资源
python3 -c "import nltk; nltk.download('wordnet'); nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('omw-1.4')"

# 启动 Gunicorn 服务器（生产环境推荐）
# Render 默认使用 $PORT 环境变量，所以我们使用它
exec gunicorn --bind 0.0.0.0:\$PORT app:app
