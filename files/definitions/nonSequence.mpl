(nonSequence[N,s,+,ns,n,seq,z0,z1,sn]) :=
(&
    (limitSequence[N,+,n,ns,seq])
    (&
        (in2[n,sn,s])
        (&
            (in2[sn,z0,ns])
            (in2[sn,z1,ns])
        )
    )
)
