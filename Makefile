DEMO := docker compose --file demo/compose.yaml

.PHONY: demo demo-down

# Run every pipeline step on the synthetic demo corpus, then serve the API and the web UI at
# http://127.0.0.1:8000/ui/ (DEMO_PORT changes the port). Needs Docker only; stop with Ctrl-C.
demo:
	$(DEMO) up --build

# Remove the demo's containers and database.
demo-down:
	$(DEMO) down --volumes
