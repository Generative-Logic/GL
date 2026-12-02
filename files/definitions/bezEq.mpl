(bezEq[N,+,*,i1,a,x,b,y]) :=
!(>[u]
    (in[u,N])
    (>[v]
        (in[v,N])
        !(&
            (&
                (in3[a,x,u,*])
                (in3[b,y,v,*])
            )
            (in3[v,i1,u,+])
        )
    )
)
