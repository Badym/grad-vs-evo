# Zbiorczy wynik

## Pytanie

Która metoda jest najlepsza ogólnie, a nie tylko na jednym zbiorze?

## Ustawienia

| | |
|---|---|
| Zbiory | dwa księżyce, Iris, Wine, Breast Cancer, odręczne cyfry (sieć z 32 neuronami ukrytymi), bazgroły |
| Metody | Adam, SGD, algorytm genetyczny, strategia ewolucyjna |
| Co porównujemy | średnią trafność na teście z gotowych porównań E1–E4; niczego nie uczymy od nowa |
| Testy | Friedmana (czy metody w ogóle się różnią) i Nemenyiego (które pary), według Demšara (2006) |

Na każdym zbiorze metody dostają miejsca od 1 do 4, a potem liczymy średnie miejsce. XOR i parzystość są pominięte, bo nie mają danych testowych, a E5, bo tam neurony są inne. Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Średnie miejsca metod](miejsca.png)

| Zbiór | Gradient (Adam) | Gradient (SGD) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| Dwa księżyce | **96,3%** | 96,1% | 96,1% | 96,3% |
| Iris | 94,3% | 94,8% | **94,9%** | 94,4% |
| Wine | 97,6% | **97,7%** | 94,8% | 96,8% |
| Breast Cancer | **97,6%** | 97,3% | 97,2% | 97,0% |
| Odręczne cyfry | **97,0%** | 96,9% | 91,1% | 96,4% |
| Bazgroły | **75,5%** | 74,5% | 57,6% | 67,6% |
| **Średnie miejsce** | **1,7** | 2,2 | 3,2 | 3,0 |

Pełna tabela: [podsumowanie.csv](podsumowanie.csv), testy: [statystyka.csv](statystyka.csv).

## Wniosek

- Oba gradienty mają lepsze średnie miejsca niż obie ewolucje, a Adam był pierwszy na 4 z 6 zbiorów.
- **Na sześciu zbiorach nie da się jednak potwierdzić, że któraś metoda jest ogólnie lepsza** (test Friedmana: p = 0,14). Żadna para nie różni się o więcej niż różnica krytyczna (1,9 miejsca).
- Liczby w tabeli tłumaczą dlaczego. Na czterech małych zbiorach metody są prawie równe, wyjątkiem jest algorytm genetyczny na Wine. Wyraźne różnice pojawiają się dopiero na cyfrach i bazgrołach.
- Lepszy wniosek niż „gradient jest najlepszy” brzmi więc: **im trudniejsze zadanie, tym bardziej opłaca się gradient.**

## Na co uważać

- Sześć zbiorów to mało, więc test wykryje tylko dużą i stałą różnicę. Brak potwierdzenia nie znaczy, że metody są równe.
- Miejsca nie mówią, jak duża jest różnica. Na Iris o miejscu decydują dziesiąte części punktu, a na bazgrołach kilkanaście punktów.
- Liczy się tu tylko trafność. W tempie nauki gradient ma wyraźną przewagę na każdym z tych zbiorów poza dwoma księżycami i Breast Cancer, gdzie zależy to od rodzaju gradientu i ewolucji.
- Sam wybór sześciu zbiorów i środkowej wielkości sieci dla cyfr ustalono przed policzeniem SGD i strategii ewolucyjnej, patrz [plan pracy](../../docs/PLAN_PRACY.md), punkt 5.

## Jak powtórzyć

Najpierw muszą być gotowe porównania E1–E4. Samo zestawienie trwa kilka sekund.

```
uv run python run.py zbiorczy_wynik
```
