import pytest

from timbrepro.live import resolve_device

APIS = [{"name": "MME"}, {"name": "Windows WASAPI"}]
DEVS = [
    {"name": "Microfone (USB-Audio)", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0},
    {"name": "Alto-falantes (USB-Audio)", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2},
    {"name": "LG FULL HD", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2},
    {"name": "Alto-falantes (USB-Audio)", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2},
    {"name": "Microfone (USB-Audio)", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0},
]


def test_nome_acha_entrada_e_saida_na_api():
    assert resolve_device("USB-Audio", DEVS, APIS, "WASAPI") == (4, 3)
    assert resolve_device("usb-audio", DEVS, APIS) == (0, 1)


def test_numero_de_outra_api_vira_erro_claro():
    assert resolve_device((4, 3), DEVS, APIS, "WASAPI") == (4, 3)
    with pytest.raises(ValueError, match="não serve de entrada em WASAPI"):
        resolve_device((0, 2), DEVS, APIS, "WASAPI")


def test_nome_inexistente():
    with pytest.raises(ValueError, match="nenhum dispositivo"):
        resolve_device("Blackbox", DEVS, APIS, "WASAPI")
    assert resolve_device(None, DEVS, APIS) is None
