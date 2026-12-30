# E2: Breast Cancer

## Pytanie

Czy ewolucja dorównuje gradientowi przy 30 cechach i 266 wagach?

## Ustawienia

| | |
|---|---|
| Dane | 569 próbek, 30 pomiarów komórek, 2 klasy: guz złośliwy (212) i łagodny (357) |
| Podział | 343 do nauki, 113 do walidacji, 113 do testu |
| Sieć | 30 wejść, 8 neuronów ukrytych (tanh), 2 wyjścia = 266 wag |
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
| Trafność na teście (średnia) | 97,6% | 97,3% | 97,2% | 97,0% |
| Trafność na teście (najgorsze powtórzenie) | 93,8% | 93,8% | 94,7% | 92,9% |
| Trafność bez walidacji, na końcu budżetu (średnia) | 96,6% | 96,5% | 96,9% | 96,6% |
| Przeoczone guzy złośliwe | 4,5% | 4,7% | 4,9% | 4,8% |
| Ewaluacje do 90% (mediana) | 100 | do 50 | 100 | 225 |
| Najlepszy próbny egzamin (mediana ewaluacji) | 625 | 375 | 2250 | 1750 |
| Czas całego budżetu | ok. 1,4 s | ok. 1,0 s | ok. 0,1 s | ok. 0,1 s |

Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **W trafności nie widać różnicy.** Wszystkie metody mieszczą się w 0,6 punktu procentowego, a testy nie wskazują lepszej (p co najmniej 0,20).
- **Strojenie zmieniło obraz.** W pierwszej wersji porównania, z siłą mutacji 0,3, algorytm genetyczny był o 1,3 punktu gorszy od Adama. Z dobraną siłą (0,03) stracił już tylko 0,4 punktu. Dlatego równe strojenie wszystkich metod jest tak ważne.
- Wszystkie metody się przeuczają: bez walidacji wypadają gorzej, o 0,3 do 0,9 punktu.

## Na co uważać

- Adam dostał najmniejszy ze sprawdzanych kroków (0,001).
- Klasy nie są równe: odpowiadając zawsze „łagodny”, miałoby się ok. 63% trafności.
- Regresja logistyczna, czyli model bez warstwy ukrytej, ma na tych samych podziałach średnio 97,8%. Zadanie nie wymaga więc sieci z warstwą ukrytą.
- To zbiór do porównywania metod, a nie narzędzie do diagnozy.

## Jak powtórzyć

```
uv run python run.py e2_cancer
```
