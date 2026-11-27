"""TimbrePro: pedaleira de guitarra em software com timbre ajustado por IA."""

import os

# O numpy (OpenBLAS) abre uma thread por núcleo até em multiplicações pequenas como a do mel, e
# elas disputam a CPU: medido num notebook de 14 threads, log_mel ficava cerca de 30 vezes mais
# lento (1,5 s contra 42 ms por trecho). Só vale se vier antes do primeiro import do numpy, o que
# acontece em `python -m timbrepro`. O PyTorch usa outro conjunto de threads e não é afetado.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
