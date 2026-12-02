(bez1[N,+,*,i1,a,b]) :=
!(>[x]
    (in[x,N])
    (>[y]
        (in[y,N])
        (&
            !(bezEq[N,+,*,i1,a,x,b,y])
            !(bezEq[N,+,*,i1,b,y,a,x])
        )
    )
)
