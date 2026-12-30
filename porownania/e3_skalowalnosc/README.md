# E3: Skalowalność

## Pytanie

Co się dzieje z ewolucją, gdy sieć ma coraz więcej wag? Czy przewaga gradientu rośnie razem z siecią?

## Ustawienia

| | |
|---|---|
| Dane | 1797 odręcznych cyfr (0-9), obrazki 8 na 8 punktów |
| Podział | 1079 do nauki, 359 do walidacji, 359 do testu |
| Sieć | 64 wejścia, jedna warstwa ukryta (tanh), 10 wyjść |
| Wielkości | 2, 8, 32, 128 i 512 neuronów ukrytych, czyli od 160 do 38 410 wag |
| Gradient | Adam; SGD |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3); strategia ewolucyjna (50 kopii, szum 0,05) |
| Strojenie | dla każdej wielkości sieci po 5 wartości na metodę, 3 osobne ziarna, wybór według walidacji |
| Budżet | 10 000 ewaluacji na metodę |
| Powtórzenia | 10, każde z innym podziałem danych; w danym powtórzeniu wszystkie metody dostają ten sam podział |

Co 100 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Trafność a wielkość sieci](skalowalnosc.png)

![Przebieg uczenia](krzywe.png)

![Czas uczenia](czas.png)

Średnia trafność na teście:

| Wagi | Gradient (Adam) | Gradient (SGD) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| 160 | **73,6%** | 67,3% | 43,7% | 54,7% |
| 610 | 94,8% | **95,9%** | 87,7% | 95,2% |
| 2 410 | **97,0%** | 96,9% | 91,1% | 96,4% |
| 9 610 | **97,2%** | 96,8% | 88,3% | 96,7% |
| 38 410 | **96,6%** | 96,5% | 91,8% | 95,8% |

Ile ewaluacji trzeba, żeby dojść do 90% trafności (mediana), a w nawiasie ile to trwa:

| Wagi | Gradient (Adam) | Gradient (SGD) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| 160 | nie osiągnięto | nie osiągnięto | nie osiągnięto | nie osiągnięto |
| 610 | 1400 (1,0 s) | do 100 (0,05 s) | nie osiągnięto | 5000 (0,9 s) |
| 2 410 | 500 (0,3 s) | 200 (0,1 s) | 7650 (2 s) | 3100 (0,9 s) |
| 9 610 | 200 (0,3 s) | do 100 (0,1 s) | nie osiągnięto | 2300 (1,7 s) |
| 38 410 | do 100 (0,4 s) | do 100 (0,4 s) | 6600 (19 s) | 2300 (7 s) |

„Nie osiągnięto” znaczy, że do 90% nie doszła co najmniej połowa powtórzeń. Czas to przeliczenie z czasu całego budżetu na jednym rdzeniu procesora.

Pełna tabela: [podsumowanie.csv](podsumowanie.csv), testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **Od 610 wag strategia ewolucyjna dorównuje gradientowi.** Różni się od Adama o mniej niż 1 punkt procentowy, a ostrożniejszy test nie potwierdza żadnej z tych różnic (p co najmniej 0,53).
- **Algorytm genetyczny przegrywa z gradientem przy każdej wielkości sieci**, w każdym z 10 powtórzeń, o 5 do 30 punktów. Od 610 wag tak samo wyraźnie przegrywa ze strategią ewolucyjną.
- Pytanie „czy ewolucja nadaje się do dużych sieci” nie ma więc jednej odpowiedzi. **Zależy to od rodzaju ewolucji.**
- Hipoteza H5 (przewaga gradientu rośnie z liczbą wag) **nie potwierdziła się w trafności**. Różnica jest największa przy najmniejszej sieci.
- **W tempie nauki H5 się potwierdza.** Adam potrzebuje do 90% ok. 4 razy mniej ewaluacji niż strategia ewolucyjna przy 610 wagach, a przy 38 410 wagach co najmniej 23 razy mniej.
- W najmniejszej sieci (2 neurony ukryte) wygrywa Adam. Tam trudno znaleźć dobre rozwiązanie i nawet prostszy gradient (SGD) jest wyraźnie słabszy.

## Na co uważać

- Brak potwierdzonej różnicy nie dowodzi, że metody są równe. Przy 2410 wagach zwykły test Wilcoxona wskazuje na lekką przewagę Adama nad strategią (p = 0,047).
- Zadanie jest dość łatwe: regresja logistyczna, czyli model bez warstwy ukrytej, ma na tych samych podziałach średnio 96,5%. Na trudniejszym zadaniu strategia ewolucyjna wyraźnie przegrywa z gradientem, patrz [e4_bazgroly](../e4_bazgroly/README.md).
- Dla czterech większych sieci wygrał najmniejszy sprawdzany krok Adama (0,0003), więc jeszcze mniejszy mógłby być odrobinę lepszy. Przy 610 i 38 410 wagach SGD dostał z kolei największy sprawdzany krok.
- Ewolucje na końcu budżetu nadal się uczyły, więc z większym budżetem ich wynik mógłby być lepszy.
- Strojenie i porównanie dzielą te same 1797 cyfr, tylko inaczej wylosowane. Dotyczy to wszystkich metod tak samo.
- Ewaluacja gradientu to przejście w przód i wstecz, a ewolucji tylko w przód. Dlatego obok jest też czas.
- W pierwszej wersji tego porównania była tylko jedna ewolucja, algorytm genetyczny, i wniosek brzmiał „gradient wygrywa zawsze”. Dołożenie strategii ewolucyjnej go zmieniło.

## Jak powtórzyć

Trwa ok. 30 minut (na Ryzen 5 9600X).

```
uv run python run.py e3_skalowalnosc
```
