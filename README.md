# grad-vs-evo

Środowisko badawcze do pracy magisterskiej **„Analiza porównawcza metod uczenia sieci neuronowych: gradient a ewolucja”**.

Porównuje dwa sposoby uczenia sieci neuronowych:

- **gradient** – propagacja wsteczna (SGD, Adam), a w zadaniu bez klucza odpowiedzi REINFORCE,
- **ewolucja** – neuroewolucja (algorytm genetyczny, strategia ewolucyjna, NEAT).

**Pytanie badawcze:** czy metody ewolucyjne mogą być alternatywą dla propagacji wstecznej, a jeśli tak – w jakich warunkach?

## Porównania

| Nr | Zadanie | Co sprawdza | Status |
|----|---------|-------------|--------|
| E1 | [XOR](porownania/e1_xor/README.md) | czy metody działają | **gotowe** |
| E1 | [Dwa księżyce](porownania/e1_ksiezyce/README.md) | jak sieć dzieli punkty | **gotowe** |
| E1 | [Parzystość](porownania/e1_parzystosc/README.md) | trudniejsza wersja XOR: pięć zer i jedynek | **gotowe** |
| E2 | [Iris](porownania/e2_iris/README.md) | jakość i czas na małych sieciach | **gotowe** |
| E2 | [Wine](porownania/e2_wine/README.md) | jakość i czas na małych sieciach | **gotowe** |
| E2 | [Breast Cancer](porownania/e2_cancer/README.md) | jakość i czas na małych sieciach | **gotowe** |
| E1–E2 | [NEAT](porownania/e2_neat/README.md) | czy ewolucja sama zbuduje mniejszą sieć niż ta dobrana ręcznie | **gotowe** |
| E3 | [Skalowalność](porownania/e3_skalowalnosc/README.md) | odręczne cyfry, sieć od 160 do 38 410 wag | **gotowe** |
| E4 | [Bazgroły (Quick, Draw!)](porownania/e4_bazgroly/README.md) | granice możliwości neuroewolucji: 52 650 wag | **gotowe** |
| E5 | [Księżyce bez gradientu](porownania/e5_ksiezyce/README.md) | neurony jak włączniki: co, gdy gradientu nie da się policzyć | **gotowe** |
| E5 | [Cyfry bez gradientu](porownania/e5_cyfry/README.md) | to samo na sieciach od 160 do 9610 wag | **gotowe** |
| E6 | [Autko na torze](porownania/e6_autko/README.md) | co, gdy nie ma klucza odpowiedzi, a są tylko punkty za jazdę | **gotowe** (rozszerzenie) |
| E7 | [Wiele rdzeni](porownania/e7_rdzenie/README.md) | kto zyskuje na wielu rdzeniach procesora | **gotowe** (rozszerzenie) |
| E8 | [Obraz z pamięci](porownania/e8_obraz/README.md) | sieć maluje rysunek i zdjęcia: jak dokładnie umie każda metoda | **gotowe** (rozszerzenie) |
| E8 | [Szczegóły](porownania/e8_szczegoly/README.md) | coraz drobniejsza szachownica: kiedy która metoda się poddaje | **gotowe** (rozszerzenie) |
| E9 | [Labirynt](porownania/e9_labirynt/README.md) | co, gdy punkty prowadzą w ślepy zaułek | **gotowe** (rozszerzenie) |
| E10 | [Chodzący robot](porownania/e10_chodzenie/README.md) | kto nauczy dwunożnego robota chodzić | **gotowe** (rozszerzenie) |
| E10 | [Chodzący robot, dogrywka](porownania/e10_dogrywka/README.md) | czy zdecydowała metoda, czy jej ustawienie | **gotowe** (rozszerzenie) |
| – | [Zbiorczy wynik](porownania/zbiorczy_wynik/README.md) | wszystkie metody na sześciu zbiorach naraz (E1–E4) | **gotowe** |

Każde porównanie ma własny folder w `porownania/` z ustawieniami, wykresem i wnioskiem. E1–E5 są liczone według [jednego schematu](docs/PLAN_PRACY.md): te same metody, takie samo strojenie i taki sam budżet dla każdej.

## Dokumentacja

- [Jak to działa](docs/JAK_TO_DZIALA.md) – każda metoda, trening i wyniki prostym językiem, ze ściągą i pytaniami na obronę
- [Struktura projektu](docs/STRUKTURA.md) – foldery, interfejs, kolejność budowy
- [Plan pracy](docs/PLAN_PRACY.md) – zakres, harmonogram, zasady porównania, literatura

## Status

Gotowe są porównania E1–E5 ze zbiorczym wynikiem i NEAT, rozszerzenia E6–E10 oraz interfejs. Które rozszerzenia wejdą do pracy, zależy od promotora.

## Uruchomienie

Potrzebne jest [uv](https://docs.astral.sh/uv/), które samo pobierze Pythona 3.12 i biblioteki.

```
uv sync                        # instalacja
uv run python run.py e1_xor    # jedno porównanie (nazwa folderu z porownania/)
uv run python run.py e3_skalowalnosc --dolicz    # tylko metody, których jeszcze nie ma
uv run python run.py e10_chodzenie    # kilka godzin; po przerwaniu liczy dalej od zapisu
uv run streamlit run app.py    # interfejs w przeglądarce
uv run pytest                  # testy
```

Interfejs pokazuje wszystkie gotowe porównania i pozwala uczyć sieć na żywo, z wybranym zadaniem, wielkością sieci i budżetem. Nauczone sieci zapisują się w folderze `checkpoints/` i wracają po ponownym otwarciu strony. Można też samemu narysować cyfrę albo bazgroł i zobaczyć, co rozpoznają sieci. W zakładce „Autko” widać, jak 50 autek uczy się jeździć po torze, w zakładce „Labirynt”, jak roboty szukają wyjścia z pułapki, w zakładce „Robot”, jak dwunożny robot uczy się chodzić, a w zakładce „Obraz”, jak sieć maluje z pamięci obraz albo własne zdjęcie. W zakładce „Hodowla” to użytkownik wybiera, które obrazy mają się rozmnażać.

## Dane

Iris, Wine, Breast Cancer i odręczne cyfry pochodzą z biblioteki scikit-learn. Bazgroły to część [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) (Google, licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) i pobierają się same przy pierwszym użyciu. Zdjęcia w E8 też są z scikit-learn: `flower.jpg` ([vultilion](https://www.flickr.com/photos/vultilion/6056698931/)) i `china.jpg` ([danielbuechele](https://www.flickr.com/photos/danielbuechele/6061409035/)), licencja [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), tu przycięte i zmniejszone. Tory dla autka, labirynty, rysunek buźki i szachownice program tworzy sam. Chodzący robot w E10 to symulator BipedalWalker z biblioteki [Gymnasium](https://gymnasium.farama.org/environments/box2d/bipedal_walker/) (licencja MIT).
