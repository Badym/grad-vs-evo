# Struktura projektu

Jak ułożony jest kod i gdzie czego szukać. Harmonogram i zakres badań: [PLAN_PRACY.md](PLAN_PRACY.md).

## Trzy klocki

Każde porównanie składa się z trzech wymiennych części:

| Klocek | Co to jest | Przykłady |
|--------|------------|-----------|
| **Zadanie** | czego sieć ma się nauczyć | XOR, Iris, bazgroły |
| **Sieć** | co jest uczone (wspólna dla porównywanych metod) | 2-4-1, 4-8-3 |
| **Metoda** | jak jest uczone | Adam, SGD, GA, ES, NEAT |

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
│   │   ├── strojenie.csv jakie ustawienia sprawdzono i co wygrało
│   │   ├── blad.png      błąd w trakcie uczenia
│   │   ├── trafnosc.png  trafność na danych testowych
│   │   ├── mapa.png      podział punktów (tylko zadania na płaszczyźnie)
│   │   ├── walidacja.png próbny egzamin
│   │   ├── pomylki.png   która klasa z którą się myli
│   │   └── statystyka.csv testy, czy różnica jest prawdziwa
│   ├── e1_parzystosc/
│   ├── e1_ksiezyce/
│   ├── e2_iris/, e2_wine/, e2_cancer/
│   ├── e2_neat/          także rozmiary i rysunki znalezionych sieci
│   ├── e3_skalowalnosc/  także wykresy dla każdej wielkości sieci
│   ├── e4_bazgroly/      także przykładowe odpowiedzi
│   ├── e5_ksiezyce/
│   ├── e5_cyfry/
│   ├── e6_autko/         także trasy przejazdów i wyniki każdego powtórzenia
│   ├── e7_rdzenie/       sam pomiar czasu
│   ├── e8_obraz/         także namalowane obrazy
│   ├── e8_szczegoly/     to samo dla coraz drobniejszego wzoru
│   ├── e9_labirynt/      także miejsca, w których kończyły roboty
│   ├── e10_chodzenie/    także sylwetki idącego robota
│   ├── e10_dogrywka/     to samo z drugim ustawieniem każdej metody
│   └── zbiorczy_wynik/   wszystkie metody na sześciu zbiorach naraz
│
├── src/
│   ├── siec.py           wspólna sieć
│   ├── siec_neat.py      sieć o dowolnej budowie, tylko dla NEAT
│   ├── eksperyment.py    uczenie jedną metodą, zapis przebiegu i podsumowanie
│   ├── na_zywo.py        uczenie krok po kroku dla interfejsu
│   ├── wykresy.py        wszystkie wykresy w jednym stylu
│   ├── statystyka.py     testy statystyczne
│   ├── skalowalnosc.py   strojenie, powtórzenia i pomiar czasu: dla jednej sieci albo coraz większej
│   ├── doliczanie.py     nowa metoda w gotowym porównaniu, bez liczenia starych od nowa
│   ├── zbiorcze.py       zestawienie gotowych porównań i test na wielu zbiorach
│   ├── porownanie_neat.py  NEAT na zadaniach z E1 i E2: wielkość sieci i trafność
│   ├── rdzenie.py        pomiar czasu na wielu rdzeniach
│   ├── jazda.py          porównanie z autkiem: trzy sposoby dawania punktów
│   ├── podglad_jazdy.py  zapis nauki autek dla interfejsu
│   ├── strona_autko.py   zakładka „Autko” w interfejsie
│   ├── ucieczka.py       porównanie z labiryntem: z pułapką i bez niej
│   ├── podglad_labiryntu.py  zapis nauki robotów dla interfejsu
│   ├── strona_labirynt.py  zakładka „Labirynt” w interfejsie
│   ├── nauka_chodzenia.py  porównanie z chodzącym robotem: nocna nauka z zapisem i wznawianiem
│   ├── komputer.py       blokada uśpienia i niski priorytet na czas długiego liczenia
│   ├── podglad_robota.py nagrania spacerów dla interfejsu
│   ├── strona_robot.py   zakładka „Robot” w interfejsie
│   ├── animacja_robota.py  chodzący robot na stronie
│   ├── animacja.py       ruchome autka i roboty na stronie
│   ├── obrazy.py         porównanie z malowaniem obrazu i zapis nauki dla interfejsu
│   ├── strona_obraz.py   zakładka „Obraz” w interfejsie
│   ├── hodowla.py        algorytm genetyczny, w którym obrazy ocenia człowiek
│   ├── strona_hodowla.py zakładka „Hodowla” w interfejsie
│   ├── rysowanie.py      pole do rysowania cyfry w interfejsie
│   ├── zapis.py          zapis nauczonych sieci do folderu checkpoints/
│   ├── zadania/          xor.py, parzystosc.py, ksiezyce.py, iris.py, autko.py, tory.py, labirynt.py, labirynty.py, obraz.py, chodzenie.py, ...
│   └── metody/           gradient.py, genetyczny.py, strategia.py, neat.py, reinforce.py, ppo.py, nowosc.py, losowanie.py
│
├── tests/                sprawdzenie, czy kod działa
├── results/              surowe wyniki CSV (poza repozytorium)
├── data/                 pobrane rysunki Quick, Draw! (poza repozytorium)
├── checkpoints/          sieci nauczone w interfejsie (poza repozytorium)
└── docs/                 plan pracy, opis projektu i dokument do nauki (JAK_TO_DZIALA.md)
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
| `e1_xor` | XOR | czy metody w ogóle działają |
| `e1_ksiezyce` | dwa księżyce (punkty na płaszczyźnie) | widać na obrazku, jak sieć dzieli punkty |
| `e1_parzystosc` | czy wśród pięciu zer i jedynek jest nieparzysta liczba jedynek | XOR w trudniejszej wersji |
| `e2_iris`, `e2_wine`, `e2_cancer` | małe zbiory danych | jakość i czas na małych sieciach |
| `e2_neat` | sześć zadań z E1 i E2, sieć buduje się sama | czy NEAT znajdzie mniejszą sieć niż ta dobrana ręcznie |
| `e3_skalowalnosc` | to samo zadanie, coraz większa sieć | kiedy ewolucja przestaje dawać radę |
| `e4_bazgroly` | rozpoznawanie bazgrołów z gry Quick, Draw! | granice możliwości neuroewolucji |
| `e5_ksiezyce` | dwa księżyce, neurony jak włączniki | co, gdy gradientu nie da się policzyć |
| `e5_cyfry` | odręczne cyfry, neurony jak włączniki, coraz większa sieć | jak to zależy od wielkości sieci |
| `e6_autko` | jazda po torze, tylko punkty zamiast klucza odpowiedzi | gdzie ewolucja może mieć przewagę |
| `e7_rdzenie` | sam pomiar czasu na 1–6 rdzeniach | kto zyskuje na wielu rdzeniach |
| `e8_obraz` | malowanie obrazu z pamięci | czy ewolucja umie dopracować szczegóły |
| `e8_szczegoly` | coraz drobniejsza szachownica i buźka z różną ceną szczegółów | jak drobny wzór umie namalować każda metoda i dlaczego |
| `e9_labirynt` | robot w labiryncie, z pułapką po drodze do mety i bez niej | co, gdy punkty prowadzą w ślepy zaułek |
| `e10_chodzenie` | dwunożny robot uczy się chodzić, 20 mln kroków symulatora na naukę | co, gdy zadanie jest długie i trudne, a gradient jest w mocnej wersji (PPO) |
| `e10_dogrywka` | ten sam robot, drugie ustawienie każdej metody | czy zdecydowała metoda, czy jej ustawienie |
| `zbiorczy_wynik` | sześć zbiorów z E1–E4 naraz | która metoda jest najlepsza ogólnie, a nie na jednym zbiorze |

E1–E5 są liczone według jednego schematu, opisanego w [planie pracy](PLAN_PRACY.md), w punkcie 5.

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
- **Na żywo** – wybór zadania, metod, wielkości sieci i budżetu, przycisk Start i wykres rysowany w trakcie uczenia. Przy XOR i księżycach także obrazek, jak sieć dzieli płaszczyznę, a przy parzystości wszystkie układy z odpowiedziami. Po uczeniu można sprawdzić sieć na nowych punktach albo na własnym przykładzie, np. podać wymiary kwiatka albo narysować cyfrę. Nauczone sieci zapisują się same i wracają po ponownym otwarciu strony.
- **Autko** – 50 autek uczy się jeździć po torze, a potem najlepsze z każdej metody ścigają się na torze, którego nie widziały.
- **Labirynt** – roboty szukają drogi do mety, a kropki pokazują, gdzie kończyły. Widać, które metody utknęły w ślepym zaułku, a które z niego wyszły.
- **Robot** – dwunożny robot uczy się chodzić trzema metodami. Suwak pokazuje kolejne momenty nauki, od pierwszego upadku.
- **Obraz** – ta sama sieć maluje rysunek albo zdjęcie, ucząc się trzema metodami. Można wgrać własne zdjęcie; zostaje ono na komputerze.
- **Hodowla** – algorytm genetyczny bez wzoru na ocenę: użytkownik klika obrazy, które mu się podobają, a sieci, które je malują, zostają rodzicami. To pokaz, a nie porównanie z wynikiem, bo gustu nie da się zmierzyć.
- **Jak to działa** – proste wyjaśnienie obu metod i słowniczek.

Nowy folder w `porownania/` pojawia się w interfejsie sam, gdy ma `config.yaml` i `podsumowanie.csv`. Opis i wniosek są brane z jego README.

Interfejs korzysta z tego samego kodu co `run.py`. Wyniki do pracy pochodzą tylko z `run.py` i zapisanych ustawień, żeby dało się je powtórzyć. Zakładka „Na żywo” służy do pokazywania, np. na obronie.

## Kolejność budowy

- [x] 1. Instalacja, wspólna sieć, XOR uczony Adamem i algorytmem genetycznym
- [x] 2. Zapis wyników, wykres, pierwszy gotowy folder `e1_xor`
- [x] 3. Dwa księżyce i obrazek podziału płaszczyzny
- [x] 4. Iris, Wine, Breast Cancer z powtórzeniami, walidacją i równym budżetem
- [x] 5. Interfejs: przegląd, wyniki, uczenie na żywo
- [x] 6. Strategia ewolucyjna i SGD
- [x] 7. Skalowalność na odręcznych cyfrach, sieć bez gradientu, bazgroły z Quick, Draw!, parzystość
- [x] 8. Rozszerzenia: autko na torze, malowanie obrazu i szczegóły
- [x] 9. Jeden schemat dla E1–E5: te same metody, strojenie wszędzie, walidacja
- [x] 10. Testy statystyczne: dla par metod i test Friedmana dla wielu zbiorów
- [x] 11. NEAT, napisany od zera
- [x] 12. Pomiar na wielu rdzeniach
- [x] 13. Labirynt z pułapką i nagroda za nowość
- [x] 14. Chodzący robot: nocna nauka z zapisem i wznawianiem
