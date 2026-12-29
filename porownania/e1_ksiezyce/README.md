# E1: dwa księżyce

## Pytanie

Jak gradient i ewolucja uczą sieć rozdzielać dwie grupy punktów i jak ta sieć radzi sobie z punktami, których nie widziała?

## Ustawienia

| | |
|---|---|
| Dane | 200 punktów do uczenia, 1000 innych punktów do sprawdzenia (szum 0,2) |
| Sieć | 2 wejścia, 8 neuronów ukrytych (tanh), 1 wyjście = 33 wagi |
| Metody | Adam; algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 20, każde z innymi punktami i wagami; w danym powtórzeniu obie metody dostają te same punkty |

Zadanie jest rozwiązane, gdy trafność na danych testowych osiąga 95%. Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Podział punktów w trakcie uczenia](mapa.png)

![Trafność na danych testowych](trafnosc.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Ewolucja (GA) |
|---|---|---|
| Osiągnęły 95% w trakcie uczenia | 20/20 | 20/20 |
| Ewaluacje do 95% (mediana) | 525 | 2675 |
| Nadal co najmniej 95% na końcu budżetu | 13/20 | 16/20 |
| Trafność na końcu (mediana) | 95,3% | 96,0% |
| Błąd na danych uczących na końcu (mediana) | 0,012 | 0,073 |
| Czas całego budżetu (mediana) | ok. 1,1 s | ok. 0,03 s |

## Wniosek

- Obie metody dochodzą do podobnej trafności, ale gradient potrzebuje ok. 5 razy mniej ewaluacji.
- Gradient uczony za długo **przeucza się**: błąd na danych uczących dalej spada, a trafność na nowych punktach maleje. Na mapie widać, jak granica wygina się do pojedynczych punktów.
- U ewolucji przeuczenia tu nie widać. W dodatkowej próbie z budżetem 200 000 ewaluacji (20 powtórzeń) trafność na nowych punktach stała w miejscu, ok. 96%. Możliwy powód, jeszcze niesprawdzony: mutacja o stałej sile jest zbyt gruba, żeby dopasować granicę do pojedynczych punktów.

## Na co uważać

- Przewaga ewolucji na końcu (0,7 punktu procentowego) jest mała i nie sprawdzona testem statystycznym. Zatrzymanie gradientu wcześniej by ją usunęło: po ok. 1000 ewaluacji ma on 96,5%.
- Ustawienia metod nie były strojone.
- Mapa pokazuje jedno powtórzenie (ziarno 0), a tabela wszystkie 20.
- W kolejnych porównaniach potrzebny jest zbiór walidacyjny, żeby uczciwie wybrać moment zatrzymania.

## Jak powtórzyć

```
uv run python run.py e1_ksiezyce
```
