# 贡献指南

以简单可复现的场景提交改动。问题报告包含运行方式、期望与实际行为、前后端版本，以及经过清理的错误信息。与模型、样本或配对分母相关的问题请附数据模式和评测项目。

## 本地开发

```bash
python -m pip install -e ".[test]"
npm ci --prefix frontend
npm run build --prefix frontend
python -m platform_app serve --seed-demo
```

修改界面时，可用 `python -m platform_app serve --seed-demo --dev-cors` 启动后端，再运行 `npm run dev --prefix frontend` 启用 Vite 热更新。

需要查看接口文档时，使用 `python -m platform_app serve --api-docs` 启动，再打开 [本地 Swagger UI](http://127.0.0.1:8765/api/docs)。

## 发布前检查

```bash
python -m unittest discover -s tests -p 'test_platform_fullstack_fastapi.py' -v
python -m unittest discover -s tests -p 'test_platform_defense_ab.py' -v
python -m unittest discover -s tests -p 'test_platform_refusal_regression.py' -v
python -m platform_app smoke --db .work/release-smoke/runs.sqlite3 --output-dir .work/release-smoke
npx --prefix frontend playwright install chromium
npm run test:browser --prefix frontend
```

浏览器用例创建临时 SQLite 并使用模型替身。修改前端后，请重新生成 `platform_app/web_dist/`，以便轻量检出可直接使用 Python 启动。涉及真实模型的验证在本机执行，公开说明中仅列经授权的汇总与复现口径。

更新公开合成快照时，运行 `python scripts/build_public_demo.py --output platform_app/demo_seed_runs.json`。

发布说明记录用户可见变化、测试覆盖和已知范围。版本号应对齐 Python 包、API 元数据与前端包。

## 实验材料

实验更新随仓库提交可公开的协议、汇总、验证命令和相关测试。记录模型版本、样本范围、评测条件、判据、分母和缺失情况。标清实测、历史重放与合成模拟的来源。

发布前审查暂存差异。逐图候选、真实测试图、权重、私有逐条原答、凭据和原始日志保存在受控目录。公开示例优先使用合成样本。
