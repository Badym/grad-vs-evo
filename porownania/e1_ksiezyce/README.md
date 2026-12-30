# E1: dwa księżyce

## Pytanie

Jak gradient i ewolucja uczą sieć rozdzielać dwie grupy punktów i jak ta sieć radzi sobie z punktami, których nie widziała?

## Ustawienia

| | |
|---|---|
| Dane | 200 punktów do nauki, 200 do walidacji i 1000 do testu (szum 0,2) |
| Sieć | 2 wejścia, 8 neuronów ukrytych (tanh), 1 wyjście = 33 wagi |
| Gradient | Adam; SGD |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3); strategia ewolucyjna (50 kopii, szum 0,05) |
| Strojenie | po 5 wartości na metodę, 3 osobne ziarna, wybór według walidacji |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 20, każde z innymi punktami i wagami; w danym powtórzeniu wszystkie metody dostają te same punkty |

Co 50 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Podział punktów w trakcie uczenia](mapa.png)

![Trafność na danych testowych](trafnosc.png)

![Błąd na danych walidacyjnych](walidacja.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Gradient (SGD) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| Trafność na teście (średnia) | 96,3% | 96,1% | 96,1% | 96,3% |
| Trafność na teście (najgorsze powtórzenie) | 95,0% | 94,3% | 94,7% | 95,1% |
| Trafność bez walidacji, na końcu budżetu (średnia) | 95,9% | 95,5% | 96,0% | 95,8% |
| Ewaluacje do 95% (mediana) | 1425 | 150 | 2675 | 1000 |
| Najlepszy próbny egzamin (mediana ewaluacji) | 2600 | 375 | 3775 | 1700 |
| Czas całego budżetu | ok. 1,1 s | ok. 0,7 s | ok. 0,03 s | ok. 0,04 s |

Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **W trafności nie widać różnicy.** Metody różnią się o najwyżej 0,3 punktu procentowego i żaden test nie wskazuje lepszej (p co najmniej 0,47).
- Najmniej ewaluacji potrzebuje SGD, najwięcej algorytm genetyczny.
- **Za długa nauka szkodzi.** Błąd na danych uczących dalej spada, a na walidacji od pewnego momentu rośnie, u SGD najwcześniej. Na mapie widać, jak granica wygina się do pojedynczych punktów. Strategia ewolucyjna też się przeucza, więc ewolucja nie chroni przed tym sama z siebie. Najmniej widać to u algorytmu genetycznego.

## Na co uważać

- Strojenie wybiera ustawienia, które dają najlepszy wynik, a nie najszybszą naukę. Adam dostał mały krok (0,003), dlatego dochodzi do 95% wolniej niż SGD. Z krokiem 0,01 wystarczało mu 525 ewaluacji.
- SGD dostał największy ze sprawdzanych kroków (3).
- Mapa pokazuje jedno powtórzenie (ziarno 0) i całą naukę do końca budżetu, a tabela wszystkie 20 i sieci wybrane przez walidację.

## Jak powtórzyć

```
uv run python run.py e1_ksiezyce
```
