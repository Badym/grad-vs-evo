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
| Metody | Adam; algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Strojenie | dla każdej wielkości sieci po 5 wartości na metodę: krok uczenia Adama i siła mutacji; wybór według walidacji, 3 osobne ziarna |
| Budżet | 10 000 ewaluacji na metodę |
| Powtórzenia | 10, każde z innym podziałem danych; w danym powtórzeniu obie metody dostają ten sam podział |

Co 100 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Trafność a wielkość sieci](skalowalnosc.png)

![Przebieg uczenia](krzywe.png)

![Czas uczenia](czas.png)

Średnia trafność na teście:

| Wagi | Gradient (Adam) | Ewolucja (GA) | Różnica |
|---|---|---|---|
| 160 | 73,6% | 43,7% | 30,0 pkt proc. |
| 610 | 94,8% | 87,7% | 7,1 pkt proc. |
| 2 410 | 97,0% | 91,1% | 5,9 pkt proc. |
| 9 610 | 97,2% | 88,3% | 8,9 pkt proc. |
| 38 410 | 96,6% | 91,8% | 4,8 pkt proc. |

Ile trzeba, żeby dojść do 90% trafności (mediana):

| Wagi | Gradient: ewaluacje | Gradient: czas | Ewolucja: ewaluacje | Ewolucja: czas |
|---|---|---|---|---|
| 160 | nie osiągnięto | – | nie osiągnięto | – |
| 610 | 1400 | ok. 0,8 s | nie osiągnięto | – |
| 2 410 | 500 | ok. 0,3 s | 7650 | ok. 2 s |
| 9 610 | 200 | ok. 0,3 s | nie osiągnięto | – |
| 38 410 | do 100 | ok. 0,4 s | 6600 | ok. 19 s |

„Nie osiągnięto” znaczy, że do 90% nie doszła co najmniej połowa powtórzeń. Czas to przeliczenie z czasu całego budżetu na jednym rdzeniu procesora.

Pełna tabela: [podsumowanie.csv](podsumowanie.csv), testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- Gradient był lepszy przy każdej wielkości sieci, w każdym z 10 powtórzeń. Potwierdzają to oba testy, także ostrożniejszy test t z poprawką na wspólne dane (p od 0,00003 do 0,010).
- Hipoteza H5 (przewaga gradientu rośnie z liczbą wag) **nie potwierdziła się w trafności**. Różnica jest największa przy najmniejszej sieci, a dalej waha się od 5 do 9 punktów procentowych.
- Większa sieć pomaga gradientowi w szybkości: do 90% potrzebuje 1400 ewaluacji przy 610 wagach, a przy 38 410 wagach najwyżej 100. U ewolucji takiego przyspieszenia nie widać, więc przy największej sieci jest wolniejsza ok. 40 razy.
- Ewolucja nie załamała się przy 38 410 wagach i nadal uczyła się na końcu budżetu. Z większym budżetem jej wynik byłby zapewne lepszy.
- Im większa sieć, tym słabsza mutacja jest potrzebna. Siła 0,3, która działała na małych zadaniach, tutaj prawie nie uczy.

## Na co uważać

- Wynik dotyczy jednego zadania, jednego budżetu i prostego algorytmu genetycznego. Inne metody ewolucyjne mogą skalować się inaczej.
- Dla czterech większych sieci wygrał najmniejszy sprawdzany krok Adama (0,0003), więc jeszcze mniejszy mógłby być odrobinę lepszy. To nie zmienia zwycięzcy.
- Strojenie ma rzadką siatkę. Przy 9610 wagach dwie siły mutacji wypadły prawie tak samo, więc spadek ewolucji w tym miejscu może wynikać z wyboru ustawień.
- Strojenie i porównanie dzielą te same 1797 cyfr, tylko inaczej wylosowane. Część późniejszych przykładów testowych brała więc udział w wyborze ustawień. Dotyczy to obu metod tak samo.
- Strojono tylko po jednym ustawieniu na metodę. Wielkość populacji i turnieju była stała.
- Ewaluacja gradientu to przejście w przód i wstecz, a ewolucji tylko w przód, więc przy tej samej liczbie ewaluacji gradient wykonuje więcej obliczeń. Dlatego obok jest też czas.
- Regresja logistyczna, czyli model bez warstwy ukrytej, ma na tych samych podziałach średnio 96,5%. Gradient jest na jej poziomie, a ewolucja wyraźnie poniżej.

## Jak powtórzyć

Trwa ok. 17 minut (na Ryzen 5 9600X).

```
uv run python run.py e3_skalowalnosc
```
