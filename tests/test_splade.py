from src.systems import get_system

corpus = {
    "d1": {"title": "Hypertension", "text": "High blood pressure increases stroke risk."},
    "d2": {"title": "Astronomy", "text": "Saturn has rings made of ice and rock."},
}

system = get_system("splade++", corpus)
print(system.search({"q1": "Does high blood pressure increase stroke risk?"}, k=2))