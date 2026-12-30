# E7: Wiele rdzeni

## Pytanie

Ewolucja ocenia 50 niezależnych sieci, więc łatwo podzielić ją między rdzenie procesora. O ile szybciej wtedy uczy? Czy gradient też na tym zyskuje?

## Ustawienia

| | |
|---|---|
| Co mierzymy | tylko czas 1000 ewaluacji; na wynik uczenia liczba rdzeni nie wpływa |
| Rdzenie | 1, 2, 3, 4 i 6 (tyle ma procesor Ryzen 5 9600X) |
| Ewolucja (GA, strategia) | populacja podzielona na równe części, każdą ocenia osobny rdzeń |
| Gradient (Adam) | jedna sieć, więc PyTorch dzieli między rdzenie samo mnożenie macierzy |
| Sieci | Iris (67 wag), odręczne cyfry (9610 wag), bazgroły (52 650 wag) |
| Powtórzenia | 5 pomiarów, w tabeli mediana |

Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Przyspieszenie](przyspieszenie.png)

Ile razy szybciej na 6 rdzeniach niż na jednym:

| Sieć | Gradient (Adam) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|
| Iris, 67 wag | 0,6 | 0,3 | 0,3 |
| Odręczne cyfry, 9610 wag | 1,2 | 2,3 | **2,7** |
| Bazgroły, 52 650 wag | 2,0 | 2,9 | **3,2** |

Czas 1000 ewaluacji na 1 i na 6 rdzeniach:

| Sieć | Gradient (Adam) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|
| Iris | 0,34 s → 0,56 s | 0,010 s → 0,034 s | 0,011 s → 0,035 s |
| Odręczne cyfry | 1,4 s → 1,2 s | 0,77 s → 0,33 s | 0,72 s → 0,27 s |
| Bazgroły | 15,5 s → 7,9 s | 8,5 s → 2,9 s | 8,0 s → 2,5 s |

Pełna tabela: [podsumowanie.csv](podsumowanie.csv).

## Wniosek

- **Na większych sieciach ewolucja zyskuje na wielu rdzeniach więcej niż gradient.** To jej prawdziwa zaleta.
- **Do ideału daleko:** 6 rdzeni daje najwyżej 3,2 raza, a nie 6. Część pracy, np. losowanie mutacji, nadal robi jeden rdzeń.
- **Małej sieci wiele rdzeni szkodzi.** Na Iris dzielenie pracy trwa dłużej niż sama praca, więc wszystkie metody zwalniają.
- **Przewagi gradientu to nie odwraca.** Na cyfrach strategia ewolucyjna dochodzi do 90% trafności ok. 6 razy wolniej od Adama na jednym rdzeniu i ok. 2,6 raza wolniej na sześciu. Na bazgrołach do 50% dochodzi na sześciu rdzeniach w ok. 6 s, a Adam w mniej niż 0,5 s.

## Na co uważać

- To pomiar na jednym domowym komputerze. Na innym procesorze liczby będą inne, a na wielu komputerach naraz ewolucja mogłaby zyskać dużo więcej. Tego tu nie sprawdzono.
- Czasy dojścia do 50% i 90% są przeliczone z liczby ewaluacji w [e3_skalowalnosc](../e3_skalowalnosc/README.md) i [e4_bazgroly](../e4_bazgroly/README.md), a nie zmierzone od nowa.
- Adam na bazgrołach prawie nie zyskuje między 2 a 4 rdzeniami, a przy 6 nagle przyspiesza. Nie sprawdzono dlaczego, więc tego skoku nie warto interpretować.
- Gradient można dzielić też inaczej, np. dając każdemu rdzeniowi część przykładów. Tu użyto tego, co PyTorch robi sam.
- Czasy w pozostałych porównaniach są mierzone na jednym rdzeniu.

## Jak powtórzyć

Trwa ok. 3,5 minuty (na Ryzen 5 9600X). W tym czasie nic innego nie powinno obciążać komputera.

```
uv run python run.py e7_rdzenie
```
