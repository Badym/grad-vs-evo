# grad-vs-evo

Środowisko badawcze do pracy magisterskiej **„Analiza porównawcza metod uczenia sieci neuronowych: gradient a ewolucja”**.

Porównuje dwa sposoby uczenia sieci neuronowych:

- **gradient** – propagacja wsteczna (SGD, Adam),
- **ewolucja** – neuroewolucja (algorytm genetyczny, strategia ewolucyjna, NEAT).

**Pytanie badawcze:** czy metody ewolucyjne mogą być alternatywą dla propagacji wstecznej, a jeśli tak – w jakich warunkach?

## Porównania

| Nr | Zadanie | Co sprawdza | Status |
|----|---------|-------------|--------|
| E1 | [XOR](porownania/e1_xor/README.md) | czy metody działają | **gotowe** |
| E1 | [Dwa księżyce](porownania/e1_ksiezyce/README.md) | jak sieć dzieli punkty | **gotowe** |
| E1 | parzystość N bitów | czy metody działają | planowane |
| E2 | [Iris](porownania/e2_iris/README.md) | jakość i czas na małych sieciach | **gotowe** |
| E2 | [Wine](porownania/e2_wine/README.md) | jakość i czas na małych sieciach | **gotowe** |
| E2 | [Breast Cancer](porownania/e2_cancer/README.md) | jakość i czas na małych sieciach | **gotowe** |
| E3 | [Skalowalność](porownania/e3_skalowalnosc/README.md) | odręczne cyfry, sieć od 160 do 38 410 wag | **gotowe** |
| E4 | [Bazgroły (Quick, Draw!)](porownania/e4_bazgroly/README.md) | granice możliwości neuroewolucji: 52 650 wag i dwie odmiany ewolucji | **gotowe** |
| E5 | [Księżyce bez gradientu](porownania/e5_ksiezyce/README.md) | neurony jak włączniki: co, gdy gradientu nie da się policzyć | **gotowe** |
| E5 | [Cyfry bez gradientu](porownania/e5_cyfry/README.md) | to samo na sieciach od 160 do 9610 wag | **gotowe** |

Każde porównanie ma własny folder w `porownania/` z ustawieniami, wykresem i wnioskiem.

## Dokumentacja

- [Struktura projektu](docs/STRUKTURA.md) – foldery, interfejs, kolejność budowy
- [Plan pracy](docs/PLAN_PRACY.md) – zakres, harmonogram, zasady porównania, literatura

## Status

Gotowe są porównania na małych zadaniach (E2 oraz XOR i dwa księżyce z E1), skalowalność (E3), bazgroły (E4), sieć bez gradientu (E5) i interfejs. Zakres kolejnych do ustalenia z promotorem.

## Uruchomienie

Potrzebne jest [uv](https://docs.astral.sh/uv/), które samo pobierze Pythona 3.12 i biblioteki.

```
uv sync                        # instalacja
uv run python run.py e1_xor    # jedno porównanie (nazwa folderu z porownania/)
uv run streamlit run app.py    # interfejs w przeglądarce
uv run pytest                  # testy
```

Interfejs pokazuje wszystkie gotowe porównania i pozwala uczyć sieć na żywo, z wybranym zadaniem, wielkością sieci i budżetem. Nauczone sieci zapisują się w folderze `checkpoints/` i wracają po ponownym otwarciu strony. Można też samemu narysować cyfrę albo bazgroł i zobaczyć, co rozpoznają sieci.

## Dane

Iris, Wine, Breast Cancer i odręczne cyfry pochodzą z biblioteki scikit-learn. Bazgroły to część [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) (Google, licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) i pobierają się same przy pierwszym użyciu.
