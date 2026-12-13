"""08 · FAIR WEATHER: the ticket of 05, in the colours it first had.

The same clear souvenir ticket as 05, drawn by 05's own code, so the two never drift apart: the rippled clear body,
the outlined name, the dock and its reflection, the canoe, the geese and the stub. Only the colours change. Where 05
is turquoise, this one is the blue 05 started in: the body tinted sky blue, the water and the stub in pool blue, the
spruces blue, the postmark and the shadows of the ripples in a deep blue, and the canoe in cedar printed in ink,
with no foil.
"""
import s05_ticket as T


def build():
    st = T.build(T.SKY)
    st.update(
        id='fair', anchor='fair', no='08', name='Fair Weather', kind='The blue ticket',
        alt='Sticker 08: a clear souvenir ticket with a scalloped stub, its clear body tinted blue and rippled with flecks '
            'of light and shade. Under the word WATERLOO in outlined capitals, the CXC logo stands in blue water as a dock '
            'of black stone blocks, with a planked deck, bollards, a ladder, fenders and a life ring, mirrored in the '
            'water, with tarred piles beside it and a far shore of spruce behind; on the water, a goat paddles a cedar '
            'canoe towards it and two Canada geese swim by. The blue stub, netted with the light on a pool floor, carries '
            'the CXC logo, a postmark with a pixel goat, the words ADMIT ONE and TICKET, and a barcode whose bars form a '
            'histogram.',
    )
    return st
