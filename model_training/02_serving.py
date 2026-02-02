# Databricks notebook source
from mlflow.deployments import get_deploy_client

client = get_deploy_client("databricks")
endpoint = client.create_endpoint(
    name="mii-endpoint",
    config={
        "served_entities": [
            {
                "name": "mii",
                "entity_name": "japan_sa_hunter.mi.mi_phase_logreg",
                "entity_version": "1",
                "workload_size": "Small",
                "scale_to_zero_enabled": True
            }
        ],
    }
)
