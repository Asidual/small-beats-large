import pytest

from fake_api import FakeAPI


@pytest.fixture
def fake_api():
    api = FakeAPI()
    yield api
    api.close()
