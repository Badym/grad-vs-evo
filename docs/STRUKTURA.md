# Struktura projektu

Jak ułożony jest kod i gdzie czego szukać. Harmonogram i zakres badań: [PLAN_PRACY.md](PLAN_PRACY.md).

## Trzy klocki

Każde porównanie składa się z trzech wymiennych części:

| Klocek | Co to jest | Przykłady |
|--------|------------|-----------|
| **Zadanie** | czego sieć ma się nauczyć | XOR, Iris, MNIST |
| **Sieć** | co jest uczone (wspólna dla porównywanych metod) | 2-4-1, 4-8-3 |
| **Metoda** | jak jest uczone | Adam, SGD, GA, ES |

Nowe zadanie albo nowa metoda to jeden nowy plik. Reszty kodu się nie rusza.

Wyjątek: NEAT sam buduje sieć, więc korzysta z tego samego zadania i budżetu, ale nie z tej samej architektury.

## Foldery

```
grad-vs-evo/
├── README.md             opis projektu i tabela wszystkich porównań
├── run.py                uruchamia jedno porównanie
├── app.py                interfejs w przeglądarce
│
├── porownania/           jedno porównanie = jeden folder
│   ├── e1_xor/
│   │   ├── config.yaml   ustawienia
│   │   ├── README.md     pytanie, wykres, wniosek
│   │   ├── podsumowanie.csv
│   │   ├── blad.png      błąd w trakcie uczenia
│   │   ├── trafnosc.png  trafność na danych testowych
│   │   ├── mapa.png      podział punktów (tylko zadania na płaszczyźnie)
│   │   ├── walidacja.png próbny egzamin (tylko zadania z walidacją)
│   │   ├── pomylki.png   która klasa z którą się myli
│   │   └── statystyka.csv testy, czy różnica jest prawdziwa
│   ├── e1_ksiezyce/
│   ├── e2_iris/
│   ├── e3_skalowalnosc/  także strojenie.csv i wykresy dla każdej wielkości sieci
│   ├── e4_bazgroly/      także strojenie.csv i przykładowe odpowiedzi
│   ├── e5_ksiezyce/
│   ├── e5_cyfry/
│   └── ...
│
├── src/
│   ├── siec.py           wspólna sieć
│   ├── eksperyment.py    powtórzenia, budżet, zapis wyników
│   ├── na_zywo.py        uczenie krok po kroku dla interfejsu
│   ├── wykresy.py        wszystkie wykresy w jednym stylu
│   ├── statystyka.py     testy statystyczne
│   ├── skalowalnosc.py   coraz większa sieć, ze strojeniem ustawień
│   ├── rysowanie.py      pole do rysowania cyfry w interfejsie
│   ├── zapis.py          zapis nauczonych sieci do folderu checkpoints/
│   ├── zadania/          xor.py, ksiezyce.py, iris.py, ...
│   └── metody/           gradient.py, genetyczny.py, strategia.py
│
├── tests/                sprawdzenie, czy kod działa
├── results/              surowe wyniki CSV (poza repozytorium)
├── data/                 pobrane rysunki Quick, Draw! (poza repozytorium)
├── checkpoints/          sieci nauczone w interfejsie (poza repozytorium)
└── docs/                 plan i notatki do pracy
```

## Opis porównania

Każdy folder w `porownania/` ma README w tym samym układzie:

1. **Pytanie** – co sprawdzam
2. **Ustawienia** – sieć, metody, budżet, liczba powtórzeń
3. **Wynik** – wykres i tabela
4. **Wniosek** – dwa, trzy zdania
5. **Jak powtórzyć** – komenda do uruchomienia

## Lista porównań

| Folder | Zadanie | Po co |
|--------|---------|-------|
| `e1_xor` | XOR | czy obie metody w ogóle działają |
| `e1_ksiezyce` | dwa księżyce (punkty na płaszczyźnie) | widać na obrazku, jak sieć dzieli punkty |
| `e1_parzystosc` | parzystość N bitów | XOR w trudniejszej wersji |
| `e2_iris`, `e2_wine`, `e2_cancer` | małe zbiory danych | jakość i czas na małych sieciach |
| `e3_skalowalnosc` | to samo zadanie, coraz większa sieć | kiedy ewolucja przestaje dawać radę |
| `e4_bazgroly` | rozpoznawanie bazgrołów z gry Quick, Draw! | granice możliwości neuroewolucji |
| `e5_ksiezyce` | dwa księżyce, neurony jak włączniki | co, gdy gradientu nie da się policzyć |
| `e5_cyfry` | odręczne cyfry, neurony jak włączniki, coraz większa sieć | jak to zależy od wielkości sieci |

## Dlaczego zaczynam od XOR

- Ma 4 przykłady, więc liczy się bardzo szybko i łatwo znaleźć błąd w kodzie.
- Sieć bez warstwy ukrytej go nie rozwiąże, więc wynik pokazuje, że uczenie działa.
- Jest klasycznym testem w literaturze, także w pracy o NEAT (Stanley, Miikkulainen 2002).

XOR to test programu, a nie dowód w pracy: jest za łatwy i nie ma zbioru testowego.

| Inny kandydat na start | Dlaczego nie jako pierwszy |
|------------------------|----------------------------|
| AND, OR | za łatwe, wystarczy sieć bez warstwy ukrytej |
| dwa księżyce | dobre i efektowne, dlatego są zaraz po XOR |
| Iris | dochodzi podział danych i skalowanie, więc trudniej znaleźć błąd |
| MNIST | za duży, każda próba trwa dłużej |

## Interfejs

Strona uruchamiana lokalnie w przeglądarce (Streamlit): `uv run streamlit run app.py`. Zakładki:

- **Przegląd** – jedna tabela ze wszystkimi porównaniami.
- **Wyniki** – wybór porównania z listy, wykresy, tabela i wniosek.
- **Na żywo** – wybór zadania, metod, wielkości sieci i budżetu, przycisk Start i wykres rysowany w trakcie uczenia. Przy XOR i księżycach także obrazek, jak sieć dzieli płaszczyznę. Po uczeniu można sprawdzić sieć na nowych punktach albo na własnym przykładzie, np. podać wymiary kwiatka albo narysować cyfrę. Nauczone sieci zapisują się same i wracają po ponownym otwarciu strony.
- **Jak to działa** – proste wyjaśnienie obu metod i słowniczek.

Nowy folder w `porownania/` pojawia się w interfejsie sam, gdy ma `config.yaml` i `podsumowanie.csv`. Opis i wniosek są brane z jego README.

Interfejs korzysta z tego samego kodu co `run.py`. Wyniki do pracy pochodzą tylko z `run.py` i zapisanych ustawień, żeby dało się je powtórzyć. Zakładka „Na żywo” służy do pokazywania, np. na obronie.

## Kolejność budowy

- [x] 1. Instalacja, wspólna sieć, XOR uczony Adamem i algorytmem genetycznym
- [x] 2. Zapis wyników, wykres, pierwszy gotowy folder `e1_xor`
- [x] 3. Dwa księżyce i obrazek podziału płaszczyzny
- [x] 4. Iris, Wine, Breast Cancer z powtórzeniami, walidacją i równym budżetem
- [x] 5. Interfejs: przegląd, wyniki, uczenie na żywo
- [ ] 6. Strategia ewolucyjna (gotowe), SGD, NEAT (po rozmowie z promotorem)
- [ ] 7. Skalowalność na odręcznych cyfrach (gotowe), sieć bez gradientu (gotowe), bazgroły z Quick, Draw! (gotowe), parzystość
- [ ] 8. Testy statystyczne (dla dwóch metod gotowe, test Friedmana dla wielu metod i zbiorów później)
