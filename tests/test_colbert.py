from src.common import set_seed
from src.systems import get_system

set_seed()

corpus = {
    "d1": {
        "title": "Hypertension",
        "text": "High blood pressure increases the risk of stroke.",
    },
    "d2": {
        "title": "Astronomy",
        "text": "Saturn has rings made of ice and rock.",
    },
}

system = get_system("colbertv2", corpus)
print(system.search(
    {"q1": "Does high blood pressure increase stroke risk?"},
    k=2,
))