# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Reinício diário do app
# MAGIC
# MAGIC Na Free Edition o app para sozinho depois de cerca de 24 h ligado. Este job, agendado todo dia, para e liga o app de novo
# MAGIC para que a lista e a simulação fiquem sempre disponíveis.

# COMMAND ----------

dbutils.widgets.text("app_name", "passos-magicos-app")
APP = dbutils.widgets.get("app_name")

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
state = w.apps.get(APP).compute_status.state.value
print(f"antes: {state}")
if state not in ("STOPPED", "ERROR"):
    w.apps.stop_and_wait(APP)
w.apps.start_and_wait(APP)
app = w.apps.get(APP)
print(f"depois: {app.compute_status.state.value} · {app.url}")
assert app.compute_status.state.value == "ACTIVE", "o app não voltou"
