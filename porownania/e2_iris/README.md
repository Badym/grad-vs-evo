# E2: Iris

## Pytanie

Czy na małej sieci i prawdziwych danych ewolucja dorównuje gradientowi (hipoteza H2)?

## Ustawienia

| | |
|---|---|
| Dane | 150 kwiatków, 4 wymiary, 3 gatunki po 50 sztuk |
| Podział | 90 do nauki, 30 do walidacji, 30 do testu, w każdej części po równo gatunków |
| Sieć | 4 wejścia, 8 neuronów ukrytych (tanh), 3 wyjścia = 67 wag |
| Gradient | Adam; SGD |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3); strategia ewolucyjna (50 kopii, szum 0,05) |
| Strojenie | po 5 wartości na metodę, 3 osobne ziarna, wybór według walidacji |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 30, każde z innym podziałem kwiatków; w danym powtórzeniu wszystkie metody dostają ten sam podział |

Co 50 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Trafność na danych testowych](trafnosc.png)

![Błąd na danych walidacyjnych](walidacja.png)

![Pomyłki](pomylki.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Gradient (SGD) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| Trafność na teście (średnia) | 94,3% | 94,8% | 94,9% | 94,4% |
| Trafność na teście (najgorsze powtórzenie) | 86,7% | 86,7% | 86,7% | 86,7% |
| Trafność bez walidacji, na końcu budżetu (średnia) | 93,6% | 95,2% | 94,9% | 93,9% |
| Ewaluacje do 90% (mediana) | do 50 | do 50 | 825 | 375 |
| Najlepszy próbny egzamin (mediana ewaluacji) | 150 | 1850 | 4700 | 1600 |
| Czas całego budżetu | ok. 1,3 s | ok. 0,9 s | ok. 0,04 s | ok. 0,04 s |

Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **W trafności jest praktycznie remis.** Największa różnica (0,6 punktu procentowego) jest dużo mniejsza niż jedna pomyłka na teście (3,3 punktu), a testy nie wskazują lepszej metody (p co najmniej 0,79). To zgadza się z hipotezą H2.
- Gradient osiąga 90% już przy pierwszym próbnym egzaminie. Ewolucja potrzebuje kilkuset ewaluacji.
- Adam i strategia ewolucyjna wyraźnie się przeuczają: błąd na walidacji najpierw spada, a potem rośnie.
- Setosę wszystkie metody rozpoznają prawie zawsze. Mylą versicolor z virginicą, bo te gatunki mają podobne wymiary.

## Na co uważać

- Test ma tylko 30 kwiatków, a wszystkie powtórzenia korzystają z tych samych 150, więc nie są w pełni niezależne.
- Brak wykrytej różnicy nie dowodzi, że metody są równe. Pokazuje, że różnica jest tu za mała, żeby ją zobaczyć.
- Iris jest łatwy: na tych samych podziałach regresja logistyczna, czyli model bez warstwy ukrytej, ma średnio 94,6%. To zadanie nie pokaże więc granic żadnej z metod.

## Jak powtórzyć

```
uv run python run.py e2_iris
```
