# E2: Wine

## Pytanie

Czy ewolucja nadal dorównuje gradientowi, gdy cech jest więcej (13 zamiast 4)?

## Ustawienia

| | |
|---|---|
| Dane | 178 win, 13 pomiarów chemicznych, 3 odmiany winogron (59, 71 i 48 sztuk) |
| Podział | 106 do nauki, 36 do walidacji, 36 do testu |
| Sieć | 13 wejść, 8 neuronów ukrytych (tanh), 3 wyjścia = 139 wag |
| Gradient | Adam; SGD |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3); strategia ewolucyjna (50 kopii, szum 0,05) |
| Strojenie | po 5 wartości na metodę, 3 osobne ziarna, wybór według walidacji |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 30, każde z innym podziałem danych; w danym powtórzeniu wszystkie metody dostają ten sam podział |

Co 50 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Trafność na danych testowych](trafnosc.png)

![Błąd na danych walidacyjnych](walidacja.png)

![Pomyłki](pomylki.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Gradient (SGD) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| Trafność na teście (średnia) | 97,6% | **97,7%** | 94,8% | 96,8% |
| Trafność na teście (najgorsze powtórzenie) | 88,9% | 91,7% | 86,1% | 83,3% |
| Trafność bez walidacji, na końcu budżetu (średnia) | 97,7% | 97,8% | 95,4% | 97,0% |
| Ewaluacje do 90% (mediana) | do 50 | do 50 | 800 | 250 |
| Najlepszy próbny egzamin (mediana ewaluacji) | 750 | 250 | 2800 | 2275 |
| Czas całego budżetu | ok. 1,4 s | ok. 0,9 s | ok. 0,05 s | ok. 0,05 s |

Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- Obie wersje gradientu i strategia ewolucyjna mają bardzo podobną trafność. Testy nie wskazują między nimi różnicy.
- **Algorytm genetyczny wypadł najsłabiej**, o ok. 3 punkty procentowe za gradientem i o 2 za strategią ewolucyjną.
- Nie jest to jeszcze pewne: test Wilcoxona wskazuje te różnice (p = 0,004 i 0,006 wobec gradientu, p = 0,046 wobec strategii), ale ostrożniejszy test t, który uwzględnia wspólne dane, już nie.
- Problemem algorytmu genetycznego nie jest zbyt mały budżet. Na danych do nauki dochodzi do 100%, ale znalezione rozwiązanie gorzej działa na nowych winach.
- Możliwy powód, jeszcze niesprawdzony: jego sieci mają ok. 3 razy większe wagi niż sieci Adama, bo każda mutacja dokłada losową zmianę, także do niepotrzebnych wag.

## Na co uważać

- Test ma tylko 36 win, a wszystkie powtórzenia korzystają z tych samych 178.
- Strojenie wybrało dla algorytmu genetycznego siłę mutacji 0,3 na podstawie trzech ziaren. Przy tak małej walidacji (36 win) wybór ustawień jest niepewny.
- Regresja logistyczna, czyli model bez warstwy ukrytej, ma na tych samych podziałach średnio 97,5%. Zadanie nie wymaga więc sieci z warstwą ukrytą.

## Jak powtórzyć

```
uv run python run.py e2_wine
```
