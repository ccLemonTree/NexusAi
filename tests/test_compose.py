import pathlib
import unittest


class ComposeTest(unittest.TestCase):
    def test_container_uses_its_own_application_path(self):
        compose = pathlib.Path("docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("NEXUSAI_HOME: /app", compose)

    def test_starts_with_four_uvicorn_workers_on_port_8000(self):
        compose = pathlib.Path("docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn('command: ["uvicorn", "main:app", "--workers", "4", "--host", "0.0.0.0", "--port", "8000"]', compose)
        for host_port in ("10012", "10013", "10014", "10015"):
            self.assertIn(f'"{host_port}:8000"', compose)

    def test_declares_runtime_environment(self):
        compose = pathlib.Path("docker-compose.yml").read_text(encoding="utf-8")
        for name in ("INFER_BACKEND", "TRITON_SERVER", "STRUCT_EMBEDDING_MODEL", "MILVUS_CLIENT"):
            self.assertIn(f"{name}:", compose)

    def test_allows_reranker_to_be_disabled_without_a_url(self):
        compose = pathlib.Path("docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn('RERANK_ENABLED: "${RERANK_ENABLED:-false}"', compose)
        self.assertIn('RERANKER_URL: "${RERANKER_URL:-}"', compose)

    def test_redis_detection_deployment_allows_missing_http_services(self):
        compose = pathlib.Path("docker-compose.redis.yml").read_text(encoding="utf-8")
        self.assertIn('INFER_BACKEND: "${INFER_BACKEND:-fire}"', compose)
        self.assertIn('VECTOR_SEARCH_ENABLED: "${VECTOR_SEARCH_ENABLED:-false}"', compose)
        for name in ("STRUCT_EMBEDDING_MODEL", "VLLM_BASE_URL"):
            self.assertIn(f'{name}: "${{{name}:-}}"', compose)


if __name__ == "__main__":
    unittest.main()
