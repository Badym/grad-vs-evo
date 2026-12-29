# E2: Iris

## Pytanie

Czy na małej sieci i prawdziwych danych ewolucja dorównuje gradientowi (hipoteza H2)?

## Ustawienia

| | |
|---|---|
| Dane | 150 kwiatków, 4 wymiary, 3 gatunki po 50 sztuk |
| Podział | 90 do nauki, 30 do walidacji, 30 do testu, w każdej części po równo gatunków |
| Sieć | 4 wejścia, 8 neuronów ukrytych (tanh), 3 wyjścia = 67 wag |
| Metody | Adam; algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 30, każde z innym podziałem kwiatków; w danym powtórzeniu obie metody dostają ten sam podział |

Co 50 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najlepszego próbnego egzaminu, czyli z najmniejszym błędem. Zadanie jest rozwiązane, gdy trafność na teście osiąga 90%. Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Trafność na danych testowych](trafnosc.png)

![Błąd na danych walidacyjnych](walidacja.png)

![Pomyłki](pomylki.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Ewolucja (GA) |
|---|---|---|
| Trafność na teście (średnia) | 94,7% | 94,2% |
| Trafność na teście (najgorsze powtórzenie) | 86,7% | 83,3% |
| Powtórzenia z trafnością co najmniej 90% | 29/30 | 27/30 |
| Ewaluacje do 90% (mediana) | do 50 | 450 |
| Najlepszy próbny egzamin (mediana ewaluacji) | 350 | 3100 |
| Trafność bez walidacji, na końcu budżetu (średnia) | 94,0% | 94,4% |
| Czas całego budżetu (mediana) | ok. 1,5 s | ok. 0,04 s |

W tych samych podziałach gradient był lepszy 10 razy, ewolucja 6 razy, a 14 razy był remis.

## Wniosek

- W trafności jest praktycznie remis. Różnica (0,4 punktu procentowego) jest dużo mniejsza niż jedna pomyłka na teście (3,3 punktu). To zgadza się z hipotezą H2.
- Gradient potrzebuje ok. 9 razy mniej ewaluacji, żeby najlepiej zdać próbny egzamin.
- Obie metody się przeuczają: błąd na walidacji najpierw spada, a potem rośnie. U gradientu rośnie wcześniej i mocniej.
- Setosę obie metody rozpoznają prawie zawsze. Mylą versicolor z virginicą, bo te gatunki mają podobne wymiary.

## Na co uważać

- Test ma tylko 30 kwiatków, a wszystkie powtórzenia korzystają z tych samych 150, więc nie są w pełni niezależne.
- Testy statystyczne nie wykazują różnicy (Wilcoxon p = 0,40; test t z poprawką na wspólne dane p = 0,80). Szczegóły: [statystyka.csv](statystyka.csv).
- Ustawienia metod nie były strojone.
- Iris jest łatwy: na tych samych podziałach regresja logistyczna, czyli model bez warstwy ukrytej, ma średnio 94,6%. To zadanie nie pokaże więc granic żadnej z metod.

## Jak powtórzyć

```
uv run python run.py e2_iris
```
