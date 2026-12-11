# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Guarda do app
# MAGIC
# MAGIC Na Free Edition o app para sozinho: depois de cerca de 24 h ligado ou quando a plataforma desliga a computação do workspace.
# MAGIC Este job roda a cada 2 horas: liga o app se ele estiver parado e, na execução das 6h, faz o reinício completo
# MAGIC para zerar o relógio de 24 h. Assim a lista e a simulação ficam disponíveis o dia todo.

# COMMAND ----------

dbutils.widgets.text("app_name", "passos-magicos-app")
dbutils.widgets.text("restart_hour", "6")
APP = dbutils.widgets.get("app_name")
RESTART_HOUR = int(dbutils.widgets.get("restart_hour"))

# COMMAND ----------

from datetime import datetime
from zoneinfo import ZoneInfo

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
state = w.apps.get(APP).compute_status.state.value
hour = datetime.now(ZoneInfo("America/Sao_Paulo")).hour
print(f"antes: {state} · hora local {hour}")
if state == "ACTIVE" and hour == RESTART_HOUR:
    w.apps.stop_and_wait(APP)
    state = "STOPPED"
if state != "ACTIVE":
    w.apps.start_and_wait(APP)
app = w.apps.get(APP)
print(f"depois: {app.compute_status.state.value} · {app.url}")
assert app.compute_status.state.value == "ACTIVE", "o app não voltou"
