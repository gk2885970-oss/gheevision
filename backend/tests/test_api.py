from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'ok'

def test_model_status_is_explicitly_not_ready_without_weights():
    response = client.get('/api/v1/model/status')
    assert response.status_code == 200
    assert response.json()['ready'] is False

def test_rejects_non_image_upload():
    response = client.post('/api/v1/predict', files={'file': ('note.txt', b'not an image', 'text/plain')})
    assert response.status_code == 415
